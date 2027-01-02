// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Offline cross-field validation of the typed [`BenchmarkConfig`].
//!
//! These are the raise-only cross-field invariants ported from the Python
//! `BenchmarkConfig` `@model_validator(mode="after")` methods in
//! the Python AIPerf Config-v2 implementation, plus the oracle's field-level
//! constraints (pydantic `Field(min_length=...)`, `AfterValidator`) that no
//! deserializer hook owns natively. They inspect an already-lowered typed config
//! and return an error naming the first violated invariant. Mutating
//! default-fillers (tokenizer defaulting, seed defaulting, …) are intentionally
//! not ported here — this pass only rejects, it never rewrites.

use crate::model::exchange::endpoint::EndpointAuthType;
use crate::model::metrics::{CATALOG, MetricFlags, MetricType, is_valid_steady_state_fraction};
use crate::registry::registry_id::RegistryId;
use crate::rng::dist::probability_sum_is_close;
use anyhow::{Context, Result, anyhow, bail, ensure};

use super::model::agent::{AgentEnvironmentKind, AgentKind};
use super::model::config::BenchmarkConfig;
use super::model::dataset::{
    AtifAggregatedStepPolicy, CacheBustTarget, Dataset, Distribution, RecordedAgentSourceFormat,
    is_h_cua_perf_format,
};
use super::model::metrics::Metrics;
use super::model::phase::{
    Phase, PhaseKind, PhaseRole, PhaseSessions, infer_phase_role, is_unrecognised_profiling_phase,
    reserved_phase_role, semantic_phase_role,
};
use super::model::public_catalog;
use super::model::replay_engine::ReplayEngine;
use super::model::transport::Transport;
use super::model::workload_kind::is_builtin_graph_format;
use crate::model::agent::spec::AgentPresetId;

/// Validate the cross-field invariants of a lowered [`BenchmarkConfig`].
///
/// Returns `Ok(())` when every invariant holds, or the first `Err` describing
/// the violated invariant. Ordering mirrors the Python validator ordering so
/// error messages are stable across the two implementations: the oracle's
/// field constraints bind at decode, ahead of every `mode="after"` validator,
/// so the ported field rules run first. Among the `mode="after"` rules, the
/// oracle's phase-construction (child-model) validators bind while the
/// `phases` list decodes — ahead of the parent model's own config-level
/// validators — so every ported phase-construction rule runs first (pinned ai-dynamo/aiperf @ 62510dc2b):
/// `_validate_adaptive_scale` (on AdaptiveScalePhaseMixin) and
/// `_validate_phase_constraints` (on
/// BasePhaseConfig). Both bind on
/// the same phase instance — BasePhaseConfig inherits the mixin — and
/// pydantic runs the inherited mixin
/// validator first (probed empirically), so the adaptive-scale
/// rule runs first of the group, followed by `_validate_phase_constraints`
/// in the oracle's in-function order: reserved name-kind,
/// exclude_from_results-vs-kind, stop-condition-required,
/// prefill-within-concurrency, then
/// grace-period-requires-duration, followed by the user-centric
/// subclass constraint — all ahead of the config-level
/// duplicate-phase-name rule, so a
/// both-faulty config reports the phase-construction error. The prefill-streaming rule
/// stays behind the duplicate check: its oracle counterpart
/// `validate_prefill_requires_streaming` is a parent-level validator, not
/// phase construction.
pub fn validate(cfg: &BenchmarkConfig) -> Result<()> {
    ReplayEngine::parse(cfg.replay_engine.as_deref()).map_err(anyhow::Error::msg)?;
    validate_hf_route()?;
    validate_finite_replay_eligibility(cfg)?;
    validate_models(cfg)?;
    validate_endpoint_urls(cfg)?;
    validate_tokenizer_server_url(cfg)?;
    validate_template_controls(cfg)?;
    validate_cancellation(cfg)?;
    validate_phase_count_bounds(cfg)?;
    validate_gamma_smoothness(cfg)?;
    validate_clustered_arrival_parameters(cfg)?;
    validate_phase_name_pattern(cfg)?;
    // Oracle mixin order: required fields, phase applicability, ramp inference,
    // then bounds. Native result-scope checks follow the ported kind rule.
    validate_adaptive_scale_required_fields(cfg)?;
    validate_adaptive_scale_phase_type(cfg)?;
    validate_adaptive_scale_ramp_conflicts(cfg)?;
    validate_adaptive_scale_bounds(cfg)?;
    validate_windows_reserved_phase_names(cfg)?;
    validate_reserved_phase_names(cfg)?;
    validate_exclude_from_results_matches_kind(cfg)?;
    validate_adaptive_scale_result_scope(cfg)?;
    validate_phase_stops(cfg)?;
    validate_source_paced(cfg)?;
    validate_generated_agent(cfg)?;
    validate_generated_agent_option_keys(cfg)?;
    validate_prefill_within_concurrency(cfg)?;
    validate_grace_period_requires_duration(cfg)?;
    validate_user_centric_constraints(cfg)?;
    validate_phase_names_unique(cfg)?;
    validate_network_latency(cfg)?;
    validate_runtime_workers(cfg)?;
    validate_runtime_worker_groups(cfg)?;
    validate_runtime_stats_interval(cfg)?;
    validate_runtime_api_bind(cfg)?;
    validate_profiling_phase_required(cfg)?;
    validate_kindless_measured_phases(cfg)?;
    validate_seamless_not_on_first_phase(cfg)?;
    validate_prefill_requires_streaming(cfg)?;
    validate_fixed_schedule_timing_data(cfg)?;
    validate_profiling_only_fields(cfg)?;
    validate_endpoint_profile_names(cfg)?;
    validate_control_hook_transport(cfg)?;
    validate_sigv4_auth(cfg)?;
    validate_read_idle_transport(cfg)?;
    validate_cache_bust_media_uuids(cfg)?;
    validate_system_prompt_compatibility(cfg)?;
    validate_warmup_isolation_system(cfg)?;
    validate_warmup_isolation_not_agentic_replay(cfg)?;
    validate_recorded_agent_replay(cfg)?;
    validate_agentic_cache_warmup(cfg)?;
    validate_dataset_bounds(cfg)?;
    validate_synthetic_media_bounds(cfg)?;
    validate_end_conversation_on_truncation(cfg)?;
    validate_distributions(cfg)?;
    validate_synthetic_video_audio(cfg)?;
    validate_weka_nested_timestamp_basis(cfg)?;
    validate_weka_replay_options(cfg)?;
    validate_file_dataset_source(cfg)?;
    validate_dataset_replay_options(cfg)?;
    validate_trace_synthesis_bounds(cfg)?;
    validate_public_dataset_source(cfg)?;
    validate_hf_mooncake_replay(cfg)?;
    validate_system_idle_gap_cap(cfg)?;
    validate_graph_replay_composition_controls(cfg)?;
    validate_h_cua_perf_trace_delay_flags(cfg)?;
    validate_max_context_length_scope(cfg)?;
    validate_dataset_streams(cfg)?;
    validate_plugin_forms(cfg)?;
    validate_conversation_previous_response_mutex(cfg)?;
    validate_content_server(cfg)?;
    validate_slo_metrics(cfg)?;
    validate_sketch_surfaces(cfg)?;
    validate_steady_state_fraction(cfg)?;
    validate_graph_execution_contract(cfg)?;
    validate_graph_playback_output(cfg)?;
    // Native-only surfaces with no oracle counterpart run last so every ported
    // rule keeps its existing precedence.
    validate_graph_fixed_schedule_contract(cfg)?;
    validate_agent(cfg)?;
    // This native-only backstop must not shadow the agent-specific refusal.
    validate_prefill_ramp_requires_prefill_concurrency(cfg)?;
    Ok(())
}

/// Refuse a graph run whose `fixed_schedule` phase authors trace-window offsets
/// or ramps the graph arm cannot honor.
///
/// The graph runtime refuses these in
/// `aiperf_workloads::graph::phase_runtime::validate_graph_phases`, which
/// runs during preparation, so static admission mirrors them: a graph config
/// with a `fixed_schedule` phase carrying `start_offset`/`end_offset` trace
/// filtering, or a concurrency/prefill/rate ramp, is refused before the run
/// prepares. The graph arm anchors each root at its
/// recorded offset and owns its arrival timing, so those fields are silently
/// incompatible; execution refuses rather than replay the timeline wrong. A
/// static refusal must not contradict execution; this mirrors only the
/// offsets-and-ramps subset. The separate format guard (only weka_trace and
/// tracelab support graph fixed_schedule) remains execution-only here, as do
/// warmup-handoff constraints. This is not complete graph-admission parity.
///
/// This is a native-only rule with no oracle counterpart (the graph executor is
/// a greenfield port), so it runs beside [`validate_agent`] at the end of
/// [`validate`] and changes no ported rule's precedence. Non-graph scheduled
/// lowering applies trace-window offsets, but refuses fixed_schedule ramps
/// during preparation; this graph-only static rule does not close that gap.
/// Warmup-handoff predicates also read authored phase data and could live here;
/// their deferral is a bounded scope choice, not a crate-layering limitation.
fn validate_graph_fixed_schedule_contract(cfg: &BenchmarkConfig) -> Result<()> {
    use super::model::workload_kind::{WorkloadKind, workload_kind};

    if workload_kind(cfg) != WorkloadKind::Graph {
        return Ok(());
    }
    for (index, phase) in phases(cfg).iter().enumerate() {
        let PhaseKind::FixedSchedule {
            start_offset,
            end_offset,
            ..
        } = &phase.kind
        else {
            continue;
        };
        ensure!(
            start_offset.is_none() && end_offset.is_none(),
            "graph phase {index} fixed_schedule start_offset/end_offset trace filtering is not \
             supported on the graph arm; author the offsets on the dataset or remove them"
        );
        ensure!(
            phase.common.concurrency_ramp.is_none()
                && phase.common.prefill_ramp.is_none()
                && phase.common.rate_ramp.is_none(),
            "graph phase {index} fixed_schedule phases own their arrival timing and do not \
             accept ramps"
        );
    }
    Ok(())
}

/// A finite-replay run whose first dataset is a file with an omitted format.
///
/// An omitted file format is a supported authored state the engine
/// content-detects at load; `validate_run_static` re-validates the
/// format-resolved clone, so finite-replay-specific rules defer on the raw
/// pass and the resolved pass is the enforcing one.
///
/// Reads `datasets.first()`, matching `workload_kind`'s single-dataset
/// classification; `validate_run_outer` rejects a multi-dataset run.
fn finite_replay_format_pending(cfg: &BenchmarkConfig) -> bool {
    cfg.finite_replay == Some(true)
        && matches!(
            cfg.datasets
                .as_deref()
                .and_then(|datasets| datasets.first()),
            Some(crate::config::model::dataset::Dataset::File(file)) if file.format.is_none()
        )
}

/// Run-level `finite_replay` is honored only by the trajectory replay
/// engine's WEKA lowering. Every validation entry point (including runner-v2 runs validated
/// through `BenchmarkRun::validate_run_outer`) rejects it on any other
/// workload; otherwise the implied default request bound is cleared and the
/// flag is silently ignored, leaving an unbounded run.
pub fn validate_finite_replay_eligibility(cfg: &BenchmarkConfig) -> Result<()> {
    if cfg.finite_replay != Some(true) {
        return Ok(());
    }
    if finite_replay_format_pending(cfg) {
        return Ok(());
    }
    let agentic = selects_trajectory_engine(cfg)?;
    let format = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(crate::config::model::workload_kind::dataset_format_token);
    ensure!(
        agentic,
        "finite_replay requires a weka_trace dataset on the trajectory replay engine (or a \
         dag_jsonl dataset replayed there under timing_mode agentic_replay); configured \
         workload {:?} (dataset format {:?}) does not execute finite replay. Remove \
         finite_replay or use a weka_trace dataset with the trajectory replay engine.",
        crate::config::model::workload_kind::workload_kind(cfg),
        format
    );
    Ok(())
}

/// Post-resolution enforcement for run-level `finite_replay`.
///
/// Deferring an omitted file format is legitimate only before resolution has
/// been attempted. A pass that has just attempted resolution must treat a
/// still-unresolved source as ineligible, whether the resolver deferred or
/// reported Complete without matching a graph format: the engine would
/// execute it with `format = None`, `finite_replay` would never be read, and
/// the cleared default request bound would leave the run unbounded.
///
/// Worker-group entry re-runs `validate_run_static` before the source
/// download, so an unprobeable remote source is rejected here rather than
/// re-validated after landing.
pub fn validate_finite_replay_format_resolution(
    cfg: &BenchmarkConfig,
    deferred: bool,
) -> Result<()> {
    if cfg.finite_replay != Some(true) {
        return Ok(());
    }
    if !deferred && !finite_replay_format_pending(cfg) {
        return Ok(());
    }
    bail!(
        "finite_replay requires a weka_trace dataset on the trajectory replay engine, but the dataset \
         format could not be resolved; author `format: weka_trace` explicitly or provide \
         a local source that can be probed before execution"
    );
}

/// Whether an execution credential still contains a transport/redaction marker.
/// This is pure validation: it never reads credential environment variables.
/// Anchored: the marker must be the whole value or occupy a URL
/// credential position — never a substring of legitimate content.
pub fn is_unresolved_credential(value: &str) -> bool {
    crate::model::exchange::redact::is_unresolved_marker_value(value)
}

/// Whether a control path carries any reserved transport/redaction marker.
fn is_control_path_marker(text: &str) -> bool {
    [
        crate::model::exchange::redact::REDACTED_VALUE,
        crate::model::exchange::redact::ENV_REDACTED_VALUE,
        crate::model::exchange::redact::LOCAL_SECRET_VALUE,
    ]
    .iter()
    .any(|marker| text.contains(marker))
        || is_unresolved_credential(text)
}

/// Whether any serialized endpoint control path still carries a redaction marker.
/// Used by Kubernetes transport validation and partial named-profile admission.
pub fn endpoint_control_paths_unresolved(endpoint: &serde_json::Value) -> bool {
    let unresolved = is_control_path_marker;
    let direct = ["path", "readiness_path", "readinessPath"]
        .into_iter()
        .filter_map(|field| endpoint.get(field))
        .filter_map(serde_json::Value::as_str)
        .any(&unresolved);
    let reset = ["reset_kv_cache", "resetKvCache"]
        .into_iter()
        .filter_map(|field| endpoint.get(field))
        .filter_map(|reset| reset.get("path"))
        .filter_map(serde_json::Value::as_str)
        .any(&unresolved);
    let profiler = ["server_profiler", "serverProfiler"]
        .into_iter()
        .filter_map(|field| endpoint.get(field))
        .any(|profiler| {
            ["start_path", "startPath", "stop_path", "stopPath"]
                .into_iter()
                .filter_map(|field| profiler.get(field))
                .filter_map(serde_json::Value::as_str)
                .any(&unresolved)
        });
    direct || reset || profiler
}

/// Refuse unresolved credentials at an endpoint execution boundary, in every build.
/// Diagnostics name only supported transports, never credential values.
pub fn refuse_unresolved_endpoint_credentials(
    endpoint: &super::model::endpoint::Endpoint,
) -> Result<()> {
    let mut missing = Vec::new();
    if endpoint
        .api_key
        .as_deref()
        .is_some_and(is_unresolved_credential)
    {
        missing.push("AIPERF_INJECTED_API_KEY (or OPENAI_API_KEY)");
    }
    if endpoint
        .headers
        .iter()
        .any(|(_, value)| is_unresolved_credential(value))
    {
        missing.push("AIPERF_INJECTED_HEADERS");
    }
    if endpoint
        .urls
        .iter()
        .any(|url| is_unresolved_credential(url))
    {
        missing.push("AIPERF_INJECTED_ENDPOINT_URLS");
    }
    if endpoint
        .proxy
        .as_deref()
        .is_some_and(is_unresolved_credential)
    {
        missing.push("AIPERF_INJECTED_PROXY_URL");
    }
    if endpoint
        .template
        .as_deref()
        .is_some_and(is_unresolved_credential)
        || endpoint
            .extra
            .get("payload_template")
            .and_then(serde_json::Value::as_str)
            .is_some_and(is_unresolved_credential)
    {
        missing.push("AIPERF_INJECTED_SECRET_SLOTS (exact request-template slot)");
    }
    ensure!(
        missing.is_empty(),
        "benchmark-run contains redacted endpoint credentials; supply them through the environment variable(s): {}",
        missing.join(", ")
    );
    Ok(())
}

/// Refuse control paths whose private values were not restored by exact slots.
/// This runs after projection capture, never before it.
pub fn refuse_unresolved_endpoint_control_paths(
    endpoint: &super::model::endpoint::Endpoint,
) -> Result<()> {
    let unresolved = [
        endpoint.path.as_deref(),
        endpoint.readiness_path.as_deref(),
        endpoint
            .reset_kv_cache
            .as_ref()
            .and_then(|config| config.path.as_deref()),
        endpoint
            .server_profiler
            .as_ref()
            .and_then(|config| config.start_path.as_deref()),
        endpoint
            .server_profiler
            .as_ref()
            .and_then(|config| config.stop_path.as_deref()),
    ]
    .into_iter()
    .flatten()
    .any(is_control_path_marker);
    ensure!(
        !unresolved,
        "benchmark-run contains redacted endpoint control paths; supply exact endpoint-control-path slots through AIPERF_INJECTED_SECRET_SLOTS"
    );
    Ok(())
}

/// Check default and partial named endpoint profiles before executing a run.
pub fn refuse_unresolved_run_endpoint_credentials(cfg: &BenchmarkConfig) -> Result<()> {
    if let Some(endpoint) = &cfg.endpoint {
        refuse_unresolved_endpoint_credentials(endpoint)?;
        refuse_unresolved_endpoint_control_paths(endpoint)?;
    }
    for profile in cfg.endpoint_profiles.values() {
        let has_unresolved = profile
            .get("api_key")
            .and_then(serde_json::Value::as_str)
            .is_some_and(is_unresolved_credential)
            || profile
                .get("headers")
                .and_then(serde_json::Value::as_object)
                .is_some_and(|headers| {
                    headers
                        .values()
                        .filter_map(serde_json::Value::as_str)
                        .any(is_unresolved_credential)
                })
            || profile
                .get("urls")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|urls| {
                    urls.iter()
                        .filter_map(serde_json::Value::as_str)
                        .any(is_unresolved_credential)
                })
            || profile
                .get("proxy")
                .and_then(serde_json::Value::as_str)
                .is_some_and(is_unresolved_credential)
            || profile
                .get("template")
                .and_then(serde_json::Value::as_str)
                .is_some_and(is_unresolved_credential)
            || profile
                .get("extra")
                .and_then(serde_json::Value::as_object)
                .and_then(|extra| extra.get("payload_template"))
                .and_then(serde_json::Value::as_str)
                .is_some_and(is_unresolved_credential)
            || endpoint_control_paths_unresolved(profile);
        ensure!(
            !has_unresolved,
            "benchmark-run contains redacted named endpoint credentials; supply independent endpoint secret slots"
        );
    }
    Ok(())
}

/// Refuse a dataset path still carrying a transport/redaction marker at an
/// execution boundary.
///
/// A presigned dataset URL is a bearer credential, so the encoded CR carries
/// it redacted and the pods restore it from `AIPERF_INJECTED_DATASET_URLS`.
/// This is the backstop: a run must never attempt to fetch the literal
/// `<redacted>`.
pub fn refuse_unresolved_run_dataset_credentials(cfg: &BenchmarkConfig) -> Result<()> {
    let unresolved = cfg
        .datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|dataset| {
            matches!(
                dataset,
                super::model::dataset::Dataset::File(file)
                    if file.path.as_deref().is_some_and(is_unresolved_credential)
            )
        });
    ensure!(
        !unresolved,
        "benchmark-run contains a redacted dataset URL; supply it through the environment variable AIPERF_INJECTED_DATASET_URLS"
    );
    Ok(())
}

#[cfg(test)]
mod credential_boundary_tests {
    use super::*;

    #[test]
    fn execution_refuses_default_and_named_unresolved_slots_without_values() {
        for marker in [
            crate::model::exchange::redact::REDACTED_VALUE,
            crate::model::exchange::redact::ENV_REDACTED_VALUE,
            "<aiperf-local-secret-v1>",
        ] {
            let mut endpoint = super::super::model::endpoint::Endpoint::materialized(
                "chat",
                vec!["http://llm.test:8000".to_owned()],
            );
            endpoint.api_key = Some(marker.to_owned());
            endpoint.proxy = Some(format!("http://{marker}@proxy.test:3128"));
            let error = refuse_unresolved_endpoint_credentials(&endpoint).unwrap_err();
            assert!(error.to_string().contains("AIPERF_INJECTED_API_KEY"));
            assert!(error.to_string().contains("AIPERF_INJECTED_PROXY_URL"));
            assert!(!error.to_string().contains(marker));
            let mut cfg = BenchmarkConfig::default();
            cfg.endpoint_profiles.insert(
                "named".to_owned(),
                serde_json::json!({
                    "headers": {"X-Tenant": marker}
                }),
            );
            assert!(refuse_unresolved_run_endpoint_credentials(&cfg).is_err());
            let mut cfg = BenchmarkConfig::default();
            cfg.endpoint_profiles.insert(
                "named-proxy".to_owned(),
                serde_json::json!({"proxy": format!("http://{marker}@proxy.test:3128")}),
            );
            let error = refuse_unresolved_run_endpoint_credentials(&cfg).unwrap_err();
            assert!(error.to_string().contains("named endpoint credentials"));
            assert!(!error.to_string().contains(marker));
        }
        assert!(refuse_unresolved_run_endpoint_credentials(&BenchmarkConfig::default()).is_ok());
    }

    #[test]
    fn execution_refuses_unresolved_request_templates_in_every_profile_slot() {
        let marker = crate::model::exchange::redact::REDACTED_VALUE;
        for via_extra in [false, true] {
            let mut endpoint = super::super::model::endpoint::Endpoint::materialized(
                "template",
                vec!["http://llm.test:8000".to_owned()],
            );
            if via_extra {
                endpoint
                    .extra
                    .insert("payload_template".to_owned(), marker.into());
            } else {
                endpoint.template = Some(marker.to_owned());
            }
            let error = refuse_unresolved_endpoint_credentials(&endpoint).unwrap_err();
            assert!(error.to_string().contains("AIPERF_INJECTED_SECRET_SLOTS"));
            assert!(error.to_string().contains("exact request-template slot"));
            assert!(!error.to_string().contains(marker));

            let profile = if via_extra {
                serde_json::json!({"type": "template", "extra": {"payload_template": marker}})
            } else {
                serde_json::json!({"type": "template", "template": marker})
            };
            let mut cfg = BenchmarkConfig::default();
            cfg.endpoint_profiles.insert("named".to_owned(), profile);
            let error = refuse_unresolved_run_endpoint_credentials(&cfg).unwrap_err();
            assert!(error.to_string().contains("named endpoint credentials"));
            assert!(!error.to_string().contains(marker));
        }

        let mut cfg = BenchmarkConfig::default();
        let mut endpoint = super::super::model::endpoint::Endpoint::materialized(
            "template",
            vec!["http://llm.test:8000".to_owned()],
        );
        endpoint.template = Some("{\"prompt\": {{ texts|tojson }}}".to_owned());
        cfg.endpoint = Some(endpoint);
        refuse_unresolved_run_endpoint_credentials(&cfg)
            .expect("an ordinary authored request template remains executable");
    }

    /// A redacted dataset path is refused at the execution boundary, while a
    /// local path and a raw (direct-path) reference pass.
    #[test]
    fn execution_refuses_a_redacted_dataset_url() {
        let dataset = |path: &str| {
            serde_json::from_value::<super::super::model::dataset::Dataset>(serde_json::json!({
                "type": "file",
                "sampling": "sequential",
                "options": {},
                "path": path,
            }))
            .expect("file dataset fixture")
        };
        let mut cfg = BenchmarkConfig {
            datasets: Some(vec![dataset(
                "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>",
            )]),
            ..Default::default()
        };
        let error = refuse_unresolved_run_dataset_credentials(&cfg).unwrap_err();
        assert!(error.to_string().contains("AIPERF_INJECTED_DATASET_URLS"));
        assert!(!error.to_string().contains("<redacted>@"), "{error}");

        cfg.datasets = Some(vec![dataset("/tmp/local.jsonl")]);
        refuse_unresolved_run_dataset_credentials(&cfg).expect("a local path passes");

        cfg.datasets = Some(vec![dataset(
            "https://bucket.test/data.jsonl?X-Amz-Signature=sig-secret",
        )]);
        refuse_unresolved_run_dataset_credentials(&cfg)
            .expect("a raw direct-path reference passes");
    }

    /// Red-first negative fixtures: near-miss content that CONTAINS a
    /// marker's text as a substring but is not a marker must not be classified
    /// as unresolved, while exact markers and credential-position embeddings
    /// must. Fails against the unfixed substring detection.
    #[test]
    fn near_miss_marker_substrings_are_not_unresolved_credentials() {
        // Whole-value markers remain unresolved.
        for marker in [
            crate::model::exchange::redact::REDACTED_VALUE,
            crate::model::exchange::redact::ENV_REDACTED_VALUE,
            "<aiperf-local-secret-v1>",
        ] {
            assert!(
                is_unresolved_credential(marker),
                "exact marker {marker} must be unresolved"
            );
        }
        // A marker embedded in a URL credential position (redacted userinfo or
        // a sensitive query-parameter value) is unresolved.
        assert!(is_unresolved_credential("https://<redacted>@llm.test:8000"));
        assert!(is_unresolved_credential(
            "https://llm.test:8000/v1?api_key=<redacted>"
        ));
        // The established unresolved header shape — scheme prefix
        // plus exactly the marker — must remain flagged.
        assert!(is_unresolved_credential("Bearer <redacted>"));
        assert!(is_unresolved_credential("Bearer <aiperf-local-secret-v1>"));
        // A marker in a URL path is content even when the URL
        // carries an UNRELATED credential in its userinfo — the probe must be
        // the thing redaction erases, not merely that redaction touched the
        // URL at all.
        assert!(!is_unresolved_credential(
            "https://user:pass@host/docs/<redacted>-guide"
        ));
        // MIXED positions — the userinfo marker is a
        // credential even with a path near-miss alongside (occurrences are
        // probed independently).
        assert!(is_unresolved_credential(
            "https://<redacted>@host/docs/<redacted>-guide"
        ));
        // Near misses: legitimate content merely containing the marker text.
        // Not unresolved — these are ordinary values (a credential field's
        // value is then slot-extracted like any other authored credential).
        for near_miss in [
            "prod<aiperf-local-secret-v1>key",
            "prefix-<redacted>-suffix",
            "notes: [REDACTED:env-sourced] explained",
            "https://llm.test:8000/docs/<redacted>-guide",
            "https://llm.test:8000/search?q=<redacted>",
        ] {
            assert!(
                !is_unresolved_credential(near_miss),
                "near-miss {near_miss} must not be unresolved"
            );
        }
    }
}

/// The oracle's field-level model constraints:
/// `ModelItem.name` carries `min_length=1` and `ModelsAdvanced.items` carries
/// `min_length=1`. The `model: <name>` envelope shorthand lowers to a single
/// item, so both spellings are covered here. Messages name the field path and
/// never echo the authored value.
fn validate_models(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(models) = cfg.models.as_ref() else {
        return Ok(());
    };
    ensure!(
        !models.items.is_empty(),
        "models.items must contain at least one model"
    );
    for (index, item) in models.items.iter().enumerate() {
        ensure!(
            !item.name.is_empty(),
            "models.items[{index}].name must not be empty"
        );
        if let Some(weight) = item.weight {
            ensure!(
                weight.is_finite() && (0.0..=1.0).contains(&weight),
                "models.items[{index}].weight must be finite and in [0.0, 1.0]"
            );
        }
    }
    if matches!(
        models.strategy,
        super::model::models::ModelStrategy::Weighted
    ) {
        ensure!(
            models.items.iter().all(|item| item.weight.is_some()),
            "all models must have weights specified when using weighted strategy"
        );
        let total = models
            .items
            .iter()
            .filter_map(|item| item.weight)
            .sum::<f64>();
        ensure!(
            total.is_finite() && (0.99..=1.01).contains(&total),
            "model weights must sum to 1.0 (+/-0.01)"
        );
    }
    Ok(())
}

/// The oracle's field-level endpoint URL constraints:
/// `urls` carries `min_length=1` and each entry must pass
/// `_validate_endpoint_boundaries` after `normalize_http_urls` — surrounding
/// and embedded whitespace, scheme and host presence, the scheme allowlist,
/// and both port rules. The CLI prepends `http://` to schemeless values at
/// lowering, so this pass sees the normalized form; a hand-authored wire
/// payload carrying a schemeless value fails the same rule. The native scheme
/// allowlist (`ws(s)` and `grpc(s)` beyond the oracle's `http(s)`)
/// is shared with the engine via [`crate::model::exchange::endpoint::validate_endpoint_url`]
/// and must not narrow. Messages name the field path and never echo the
/// authored URL, which may embed credentials.
/// The analytic `dry_run` transport never dials an endpoint and legitimately
/// authors no URL.
fn validate_endpoint_urls(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    ensure!(
        !endpoint.urls.is_empty() || matches!(cfg.transport, Some(Transport::DryRun(_))),
        "endpoint.urls must contain at least one URL"
    );
    for (index, url) in endpoint.urls.iter().enumerate() {
        if let Err(error) = crate::model::exchange::endpoint::validate_endpoint_url(url) {
            bail!("endpoint.urls[{index}] {error}");
        }
    }
    Ok(())
}

/// Validate the optional server-tokenizer origin at the typed-config boundary.
pub fn validate_tokenizer_server_url(cfg: &BenchmarkConfig) -> Result<()> {
    if let Some(url) = cfg
        .tokenizer
        .as_ref()
        .and_then(|tokenizer| tokenizer.server_url.as_deref())
    {
        super::model::tokenizer::validate_server_url(url)?;
    }
    Ok(())
}

/// Template bodies and selectors are configuration controls, not payload values.
/// Raw endpoints retain their existing extra-input policy.
fn validate_template_controls(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    if endpoint.endpoint_type.0 == "template" {
        if let Some(value) = endpoint.extra.get("payload_template") {
            let kind = json_kind_name(value);
            ensure!(
                value.is_string(),
                "endpoint.extra.payload_template must be a string for template endpoints, got {kind}; \
                 use an inline template body, file path, or named template"
            );
        }
        ensure!(
            endpoint
                .extra
                .get("response_field")
                .is_none_or(serde_json::Value::is_string),
            "endpoint.extra.response_field must be a string for template endpoints; \
             use a string JMESPath selector or remove response_field for auto-detection"
        );
    }
    Ok(())
}

/// JSON kind of a raw config value, for diagnostics that name what was found
/// without echoing the value itself.
fn json_kind_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// SLO usability findings for an authored metrics policy:
/// every value must be a number, and every key must name a registered catalog
/// tag and produce one value per request — exactly what the runtime's
/// `resolve_slos` accepts, since a runtime `SloThreshold` carries a built-in
/// `MetricTagId` and nothing downstream can evaluate anything else. Returned as
/// one message per finding so `config validate`'s authored pre-flight can
/// aggregate them with its other per-phase findings; [`validate`] reports them
/// together.
pub fn slo_metric_findings(metrics: &Metrics) -> Vec<String> {
    let mut findings = Vec::new();
    let unknown = metrics
        .slos
        .keys()
        .filter(|name| {
            !CATALOG
                .iter()
                .any(|metric| metric.tag.as_str() == name.as_str())
        })
        .map(|name| format!("'{name}'"))
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        let unknown = unknown.join(", ");
        let known = CATALOG
            .iter()
            .map(|metric| metric.tag.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        findings.push(format!(
            "Unknown SLO metric(s): [{unknown}]. Known tags: {known}"
        ));
    }
    for (name, value) in &metrics.slos {
        // The oracle types `SLOsConfig` as `dict[str, float]` and fails closed
        // at load, so a non-numeric threshold is a hard error here too: the
        // runtime's `MetricsSpec::try_from` refuses it, and defaulting the whole
        // metrics policy over one mistyped value would silently discard the
        // authored SLOs, timeslice, sketch, and steady-state with it.
        if value.as_f64().is_none() {
            findings.push(format!(
                "SLO metric {name:?} must be a number, got {}; use a numeric threshold \
                 (for example 100 for 100 ms)",
                json_kind_name(value)
            ));
        }
        let Some(metric) = CATALOG
            .iter()
            .find(|metric| metric.tag.as_str() == name.as_str())
        else {
            continue;
        };
        if metric.kind != MetricType::Record
            || metric.flags.contains(MetricFlags::NO_INDIVIDUAL_RECORDS)
        {
            findings.push(format!(
                "SLO metric {name:?} does not produce one value per request"
            ));
        }
    }
    findings
}

/// Sketch retention (`--sketch-metrics`, `AIPERF_METRICS_SKETCH`, `metrics.sketch`)
/// keeps bounded-memory digests and no per-record rows or timestamps. The
/// oracle's t-digest only replaces ICL storage and keeps every other surface
/// exact, so the native all-metrics sketch cannot produce timeslice windows,
/// steady-state windows or per-record network-adjusted distributions. Asking
/// for both is a labeled refusal rather than a success that silently drops the
/// surface (sweeps are refused where the sweep is planned).
fn validate_sketch_surfaces(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(metrics) = cfg
        .metrics
        .as_ref()
        .filter(|metrics| metrics.sketch == Some(true))
    else {
        return Ok(());
    };
    let mut conflicts = Vec::new();
    if metrics.slice_duration_seconds.is_some() {
        conflicts.push("timeslices (--slice-duration / metrics.slice_duration_seconds)");
    }
    if metrics
        .steady_state
        .is_some_and(|steady_state| steady_state.enabled)
    {
        conflicts.push("steady-state windows (--steady-state)");
    }
    if cfg
        .network_latency
        .as_ref()
        .is_some_and(|policy| policy.enabled)
    {
        conflicts.push(
            "network latency adjustment (--network-latency-automatic / --network-latency-mean)",
        );
    }
    ensure!(
        conflicts.is_empty(),
        "sketch metrics (--sketch-metrics / AIPERF_METRICS_SKETCH / metrics.sketch) cannot be \
         combined with {}: sketch retention keeps no per-record timestamps or rows, so those \
         surfaces cannot be produced. Remove the sketch setting to keep exact metrics, or drop \
         the conflicting setting",
        conflicts.join(" or ")
    );
    Ok(())
}

/// The oracle checks SLO keys in `validate_config_file`,
/// after every model validator, so this runs last in [`validate`]. Sharing
/// the check here — instead of only in the CLI's `config validate` pre-flight
/// — means every `validate()` caller rejects them, including `profile`'s
/// parent-side static validation.
fn validate_slo_metrics(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(metrics) = cfg.metrics.as_ref() else {
        return Ok(());
    };
    let findings = slo_metric_findings(metrics);
    ensure!(findings.is_empty(), "{}", findings.join("\n"));
    Ok(())
}

/// The steady-state occupancy fraction must be a finite number in `(0, 1]`: it
/// is the fraction of the concurrency target that defines "steady", so a value
/// outside that interval is meaningless. The interval is owned by
/// [`crate::model::metrics::is_valid_steady_state_fraction`]. The runtime's
/// `SteadyStateConfig::effective_fraction` would otherwise silently substitute
/// the default, hiding the authored value. This covers the wire/config path
/// (including a distributed controller's decoded `BenchmarkRun`); the CLI
/// validator rejects the same range before lowering.
fn validate_steady_state_fraction(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(fraction) = cfg
        .metrics
        .as_ref()
        .and_then(|metrics| metrics.steady_state)
        .and_then(|steady_state| steady_state.fraction)
    else {
        return Ok(());
    };
    ensure!(
        is_valid_steady_state_fraction(fraction),
        "benchmark.metrics.steadyState.fraction must be a finite number in (0, 1]; got {fraction}"
    );
    Ok(())
}

fn validate_runtime_workers(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(runtime) = &cfg.runtime else {
        return Ok(());
    };
    if let Some(workers) = runtime.workers {
        ensure!(workers >= 1, "runtime.workers must be at least 1");
    }
    if let Some(minimum) = runtime.workers_min {
        ensure!(minimum >= 1, "runtime.workers_min must be at least 1");
    }
    if let (Some(workers), Some(minimum)) = (runtime.workers, runtime.workers_min) {
        ensure!(minimum <= workers, "runtime.workers_min must be <= workers");
    }
    Ok(())
}

/// Refuse a `runtime.worker_groups` above the supported topology policy.
///
/// `MAX_WORKER_GROUPS` is the largest worker-group topology AIPerf supports:
/// the kernel's `worker_group_count_for_run` clamp and the Kubernetes and
/// SLURM replica derivations all honour it. It is a supported-topology bound,
/// not an intrinsic controller admission limit — the controller's membership
/// guard is `MAX_PLANNED_MEMBERS`. An authored count above it would otherwise
/// be clamped by `worker_group_count_for_run` and run a *smaller* topology than
/// the one requested with no diagnostic anywhere in the report. `aiperf slurm
/// generate` already refuses such a count before `sbatch` grants the nodes;
/// this is the same rule at the one seam every authoring surface shares
/// (`config validate`, `config expand`, `profile`, and the worker-group role
/// all reach it through `Coordinator::validate_run_static`), so the CLI, the
/// YAML file, a sweep preview and a generated allocation cannot disagree about
/// what a runnable topology is.
///
/// The message is kept consistent with the generator's so a user who hit either
/// surface gets the same remedy.
fn validate_runtime_worker_groups(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(worker_groups) = cfg.runtime.as_ref().map(|runtime| runtime.worker_groups) else {
        return Ok(());
    };
    ensure!(
        worker_groups >= 1,
        "runtime.worker_groups must be >= 1 (got {worker_groups}); 1 is the single-process path"
    );
    ensure!(
        worker_groups <= crate::config::model::MAX_WORKER_GROUPS,
        "runtime.worker_groups must be <= {} (got {worker_groups}); {} is the largest \
         worker-group topology AIPerf supports, so a larger count would be clamped to it",
        crate::config::model::MAX_WORKER_GROUPS,
        crate::config::model::MAX_WORKER_GROUPS
    );
    Ok(())
}

fn validate_runtime_stats_interval(cfg: &BenchmarkConfig) -> Result<()> {
    if let Some(Some(seconds)) = cfg.runtime.as_ref().map(|runtime| runtime.stats_interval) {
        ensure!(
            seconds.is_finite() && (0.0..=1000.0).contains(&seconds),
            "runtime.stats_interval must be a finite number from 0 to 1000 seconds"
        );
    }
    Ok(())
}

/// The local web surface's bind contract, validated after effective
/// resolution (CLI > authored config > environment): a port is either absent
/// (surface disabled) or in `1..=65535`, and a host requires an effective
/// port. The oracle's runtime validator phrases the host rule as
/// `api_host requires api_port to be set`; the message is kept verbatim so
/// the failure names the same remedy.
fn validate_runtime_api_bind(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(runtime) = cfg.runtime.as_ref() else {
        return Ok(());
    };
    if let Some(url) = &runtime.prepared_corpus_base_url {
        crate::config::model::runtime::prepared_corpus_authority(url)?;
    }
    if let Some(port) = runtime.api_port {
        ensure!(
            port != 0,
            "runtime.api_port must be a port from 1 to 65535; 0 is not an ephemeral-port shortcut"
        );
    }
    if runtime.api_host.is_some() {
        ensure!(
            runtime.api_port.is_some(),
            "api_host requires api_port to be set"
        );
    }
    Ok(())
}

/// Content-server policy bounds, mirroring the engine boundary's
/// `ContentServerInputAdapter::validate` so a malformed enabled section fails
/// at plan time instead of at sidecar preparation. All checks are
/// side-effect-free: an absent directory is the runtime's problem, not the
/// validator's.
fn validate_content_server(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(policy) = cfg.content_server.as_ref().filter(|policy| policy.enabled) else {
        return Ok(());
    };
    ensure!(
        !policy.host.trim().is_empty(),
        "content_server.host must not be empty"
    );
    ensure!(
        !(policy.host.starts_with('[') || policy.host.ends_with(']')),
        "content_server.host must use a bare IPv6 literal rather than URL bracket syntax"
    );
    ensure!(
        policy.port > 0,
        "content_server.port must be between 1 and 65535"
    );
    ensure!(
        (100..=1_000_000).contains(&policy.max_tracked_records),
        "content_server.max_tracked_records must be between 100 and 1000000"
    );
    if let Some(path) = &policy.content_dir {
        ensure!(
            !path.as_os_str().is_empty(),
            "content_server.content_dir cannot be empty"
        );
        ensure!(
            path.is_absolute(),
            "content_server.content_dir must be absolute"
        );
    }
    if let Some(Transport::DryRun(dry_run)) = &cfg.transport {
        let clock = match dry_run.clock.as_deref() {
            Some(value) => {
                use serde::Deserialize as _;
                crate::clock::dry_run::DryRunClock::deserialize(
                    serde::de::value::StrDeserializer::<serde::de::value::Error>::new(value),
                )
                .ok()
            }
            None => Some(crate::clock::dry_run::DryRunClock::default()),
        };
        if clock.is_some_and(crate::clock::dry_run::DryRunClock::is_virtual) {
            bail!(
                "content_server is incompatible with transport.type=dry_run and \
                 transport.clock=sim (the default) because the simulated runtime disables Tokio \
                 timers; set transport.clock=real (--dry-run-clock real) or disable content_server \
                 (--no-content-server)"
            );
        }
    }
    Ok(())
}

/// Reject nonpositive dataset counts and hash-block sizes before preparation.
fn validate_dataset_bounds(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        match dataset {
            Dataset::Synthetic(synthetic) => {
                ensure!(
                    synthetic.entries != Some(0),
                    "dataset.entries must be at least 1"
                );
                ensure!(
                    synthetic.prompts.block_size != Some(0),
                    "dataset.prompts.block_size must be at least 1"
                );
            }
            Dataset::File(file) => {
                let records = file
                    .records_value()
                    .context("dataset.records must decode within the JSON number domain")?;
                if let Some(serde_json::Value::Object(pools)) = &records
                    && file.format.as_deref().is_some_and(|format| {
                        RegistryId::new(format).is_ok_and(|id| id.as_str() == "random_pool")
                    })
                {
                    ensure!(
                        !pools.is_empty(),
                        "dataset.records must contain at least one pool"
                    );
                    for (name, records) in pools {
                        ensure!(
                            !records.as_array().is_some_and(Vec::is_empty),
                            "dataset.records pool '{name}' is empty; every pool must contain at least one record"
                        );
                    }
                }
                if let Some(serde_json::Value::Array(records)) = &records {
                    ensure!(
                        !records.is_empty(),
                        "dataset.records must contain at least one record"
                    );
                }
                ensure!(
                    file.entries != Some(0),
                    "dataset.entries must be at least 1"
                );
                ensure!(
                    file.options
                        .get("block_size")
                        .is_none_or(|value| { value.as_u64().is_some_and(|size| size > 0) }),
                    "dataset.options.block_size must be a positive integer"
                );
            }
            Dataset::Public(public) => {
                ensure!(
                    public.entries != Some(0),
                    "dataset.entries must be at least 1"
                );
            }
            // Agent task corpora carry no entry/count knobs in this release.
            Dataset::AgentTasks(_) => {}
        }
    }
    Ok(())
}

/// Enforce the frozen authoring domains for synthetic-media channels and depth.
///
/// The oracle binds these while decoding: `AudioConfig.channels` is `ge=1,
/// le=2` (`src/aiperf/config/dataset/content.py:672-685` at `a56e9873`), and
/// `VideoAudioConfig` binds channels to 0..=2, depth to 8/16/24/32, and refuses
/// a codec with channels 0 (`src/aiperf/config/dataset/video.py:44-112`). These
/// authored-field rules apply even when media generation is disabled. Enabled
/// generators also reject those invalid domains, but disabled generators do
/// not run; this deliberately does not promise identical refusal timing.
///
/// This is not an exhaustive mirror of generator admission. Standalone audio
/// depth/sample-rate list constraints remain generator-side here. The oracle's
/// 8..=96 kHz video-audio range is owned by the sibling
/// `validate_synthetic_video_audio` rule, not by this channel/depth rule, and
/// this rule claims no broader static-admission parity.
fn validate_synthetic_media_bounds(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::Synthetic(synthetic) = dataset else {
            continue;
        };
        if let Some(audio) = &synthetic.audio {
            ensure!(
                audio.channels == 1 || audio.channels == 2,
                "dataset.audio.channels must be 1 or 2"
            );
        }
        if let Some(video) = &synthetic.video {
            ensure!(
                video.audio.channels <= 2,
                "dataset.video.audio.channels must be 0, 1, or 2"
            );
            ensure!(
                !(video.audio.channels == 0 && video.audio.codec.is_some()),
                "dataset.video.audio.codec is set while dataset.video.audio.channels is 0"
            );
            ensure!(
                matches!(video.audio.depth, 8 | 16 | 24 | 32),
                "dataset.video.audio.depth must be 8, 16, 24, or 32"
            );
        }
    }
    Ok(())
}

/// Enforce the oracle's sampling-distribution semantics on every wire
/// distribution (`aiperf.config.distributions`): min <= max, non-negative
/// normal mean/stddev, positive lognormal mean/median with median <= mean,
/// multimodal mixtures of >= 2 peaks with non-negative weights, and empirical
/// mixtures of >= 1 point with positive weights. Native validation tightens
/// where the oracle admits non-finite values (pydantic accepts `inf` for
/// lognormal mean/median, peak weights, and empirical point values/weights):
/// every value here must be finite, and peak weights must sum to a positive
/// total — an all-zero sum makes the oracle silently sample the last peak,
/// while the native sampler fails closed, so the config is refused here.
///
/// Only authored fields are checked: CLI overlays complete partial
/// distributions after authoring, and structural completeness (which keys a
/// given kind requires) is enforced by the engine's `DistributionSpec` decode.
fn validate_distributions(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        // The oracle's `FileDataset.osl` is a typed `SamplingDistribution`
        // (pinned ai-dynamo/aiperf @ 62510dc2b), so the same numeric
        // rules bind on it; the public variant's `osl` fallback (the restored
        // authored output-length limit) carries the same type, and the
        // agent-task variant carries no distribution fields.
        let fallback = match dataset {
            Dataset::File(file) => file.osl.as_ref(),
            Dataset::Public(public) => public.osl.as_ref(),
            _ => None,
        };
        if let Some(fallback) = fallback {
            check_distribution(fallback, "dataset.osl")?;
        }
        let Dataset::Synthetic(synthetic) = dataset else {
            continue;
        };
        check_distribution(&synthetic.prompts.isl, "dataset.prompts.isl")?;
        if let Some(osl) = &synthetic.prompts.osl {
            check_distribution(osl, "dataset.prompts.osl")?;
        }
        if let Some(entries) = &synthetic.prompts.sequence_distribution {
            ensure!(
                synthetic.prompts.random_range_ratio.is_none(),
                "dataset.prompts.random_range_ratio cannot be combined with sequence_distribution"
            );
            let mut probability_sum = 0.0;
            for (index, entry) in entries.iter().enumerate() {
                check_distribution(
                    &entry.isl,
                    &format!("dataset.prompts.sequence_distribution[{index}].isl"),
                )?;
                check_distribution(
                    &entry.osl,
                    &format!("dataset.prompts.sequence_distribution[{index}].osl"),
                )?;
                let probability = entry.probability;
                ensure!(
                    probability.is_finite() && (0.0..=100.0).contains(&probability),
                    "dataset.prompts.sequence_distribution[{index}].probability must be a finite number in [0, 100], got {probability}"
                );
                probability_sum += probability;
            }
            // Surface the sampler's sum gate at validation so a config that
            // can never build fails here. The oracle's looser config-level
            // [99, 101] pre-check is subsumed by it.
            ensure!(
                probability_sum_is_close(probability_sum),
                "dataset.prompts.sequence_distribution probabilities must sum to 100, got {probability_sum}"
            );
        }
        if let Some(images) = &synthetic.images {
            check_distribution(&images.height, "dataset.images.height")?;
            check_distribution(&images.width, "dataset.images.width")?;
        }
        if let Some(audio) = &synthetic.audio {
            check_distribution(&audio.length, "dataset.audio.length")?;
        }
        if let Some(rankings) = &synthetic.rankings {
            check_distribution(&rankings.passages, "dataset.rankings.passages")?;
            check_distribution(&rankings.passage_tokens, "dataset.rankings.passage_tokens")?;
            check_distribution(&rankings.query_tokens, "dataset.rankings.query_tokens")?;
        }
        if let Some(turns) = &synthetic.turns {
            check_distribution(turns, "dataset.turns")?;
            if let Some(expected) = distribution_expected_value(turns) {
                ensure!(
                    expected.is_finite() && expected >= 1.0,
                    "dataset.turns expected value must be >= 1, got {expected}"
                );
            }
        }
        if let Some(turn_delay_ms) = &synthetic.turn_delay_ms {
            check_distribution(turn_delay_ms, "dataset.turn_delay_ms")?;
        }
    }
    Ok(())
}

/// Enforce the oracle's video-audio sample-rate domain.
///
/// The oracle types `VideoAudioConfig.sample_rate` as `Field(ge=8.0, le=96.0)`
/// in kHz (`config/dataset/video.py:63-71` at oracle tip
/// `a56e9873`), and the accepted external contract carries the same
/// `minimum: 8.0, maximum: 96.0` (the Config v2 schema,
/// `$defs.VideoAudioConfig.properties.sampleRate`). The CLI's
/// `--video-audio-sample-rate` accepts Hz or kHz and divides values above 96 by
/// 1000 (`normalize_sample_rate_khz`), so checking the normalized kHz value
/// here reproduces the oracle's accepted set exactly: `[8, 96]` kHz or
/// `[8000, 96000]` Hz.
///
/// Synthetic-audio rates have no analogous range bound. Their list lengths
/// are enforced at authored Config-v2 validation with schema `minItems: 1`
/// (including the CLI and sweep boundary tests);
/// this rate check still does not establish full media-model parity.
fn validate_synthetic_video_audio(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::Synthetic(synthetic) = dataset else {
            continue;
        };
        let Some(video) = &synthetic.video else {
            continue;
        };
        let rate = video.audio.sample_rate;
        ensure!(
            crate::config::model::dataset::VideoAudio::sample_rate_is_valid(rate),
            "dataset.video.audio.sample_rate must be a finite value in [8, 96] kHz, got {rate}"
        );
    }
    Ok(())
}

fn validate_cancellation(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in cfg.phases.as_deref().unwrap_or_default() {
        if let Some(policy) = &phase.common.cancellation {
            ensure!(
                policy.rate.is_finite() && (0.0..=100.0).contains(&policy.rate),
                "Phase '{}': cancellation.rate must be finite and in [0, 100]",
                phase.common.name
            );
            ensure!(
                policy.delay.is_finite() && policy.delay >= 0.0,
                "Phase '{}': cancellation.delay must be finite and >= 0",
                phase.common.name
            );
        }
    }
    Ok(())
}

fn validate_network_latency(cfg: &BenchmarkConfig) -> Result<()> {
    if let Some(policy) = &cfg.network_latency {
        ensure!(
            policy.ping_interval.is_finite() && policy.ping_interval > 0.0,
            "network_latency.ping_interval must be finite and > 0"
        );
        if let Some(mean) = policy.mean_ms {
            ensure!(
                mean.is_finite() && mean >= 0.0,
                "network_latency.mean_ms must be finite and >= 0"
            );
        }
    }
    Ok(())
}

fn validate_phase_count_bounds(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in cfg.phases.as_deref().unwrap_or_default() {
        let common = &phase.common;
        ensure!(
            !(matches!(phase.kind, PhaseKind::SourcePaced { .. })
                && common.sessions.is_some_and(PhaseSessions::is_all)),
            "Phase '{}': sessions: all requires a statically loaded finite graph corpus; \
             source_paced phases require a numeric sessions bound or duration",
            common.name
        );
        let concurrency = match phase.kind {
            PhaseKind::Concurrency { concurrency } => Some(concurrency),
            PhaseKind::Poisson { concurrency, .. }
            | PhaseKind::NeymanScott { concurrency, .. }
            | PhaseKind::BartlettLewis { concurrency, .. }
            | PhaseKind::Cox { concurrency, .. }
            | PhaseKind::Gamma { concurrency, .. }
            | PhaseKind::Constant { concurrency, .. }
            | PhaseKind::UserCentric { concurrency, .. }
            | PhaseKind::FixedSchedule { concurrency, .. } => concurrency,
            // A `source_paced` concurrency overrides a streams profile's
            // root-session count; zero is refused like any other count.
            PhaseKind::SourcePaced { concurrency } => concurrency,
        };
        for (field, value) in [
            ("requests", common.requests),
            ("sessions", common.sessions.and_then(PhaseSessions::count)),
            (
                "prefill_concurrency",
                common.prefill_concurrency.map(u64::from),
            ),
            ("concurrency", concurrency.map(u64::from)),
            (
                "users",
                match phase.kind {
                    PhaseKind::UserCentric { users, .. } => Some(u64::from(users)),
                    _ => None,
                },
            ),
        ] {
            ensure!(
                value != Some(0),
                "Phase '{}': {field} must be >= 1",
                common.name
            );
        }
    }
    Ok(())
}

fn distribution_expected_value(distribution: &Distribution) -> Option<f64> {
    if let Some(value) = distribution.value.or(distribution.mean) {
        return Some(value);
    }
    if let Some(peaks) = &distribution.peaks {
        let total: f64 = peaks.iter().map(|peak| peak.weight).sum();
        return peaks.iter().try_fold(0.0, |sum, peak| {
            Some(sum + peak.weight / total * distribution_expected_value(&peak.distribution)?)
        });
    }
    distribution.points.as_ref().map(|points| {
        let total: f64 = points.iter().map(|point| point.weight).sum();
        points
            .iter()
            .map(|point| point.weight / total * point.value)
            .sum()
    })
}

fn check_distribution(distribution: &Distribution, path: &str) -> Result<()> {
    for (key, value) in [
        ("value", distribution.value),
        ("mean", distribution.mean),
        ("stddev", distribution.stddev),
        ("median", distribution.median),
        ("min", distribution.min),
        ("max", distribution.max),
    ] {
        if let Some(value) = value {
            ensure!(
                value.is_finite(),
                "{path}.{key} must be finite, got {value}"
            );
        }
    }
    if let (Some(min), Some(max)) = (distribution.min, distribution.max) {
        ensure!(
            min <= max,
            "{path} bounds invalid: min ({min}) must be <= max ({max})"
        );
    }
    if let Some(mean) = distribution.mean {
        ensure!(mean >= 0.0, "{path}.mean must be >= 0, got {mean}");
    }
    if let Some(stddev) = distribution.stddev {
        ensure!(stddev >= 0.0, "{path}.stddev must be >= 0, got {stddev}");
    }
    if let Some(median) = distribution.median {
        ensure!(
            median > 0.0,
            "{path}.median must be > 0 for a log-normal distribution, got {median}"
        );
        if let Some(mean) = distribution.mean {
            ensure!(
                mean > 0.0,
                "{path}.mean must be > 0 for a log-normal distribution, got {mean}"
            );
            ensure!(
                median <= mean,
                "{path}.median ({median}) must be <= mean ({mean})"
            );
        }
    }
    if let Some(peaks) = &distribution.peaks {
        ensure!(peaks.len() >= 2, "{path}.peaks requires at least 2 entries");
        let mut total = 0.0;
        for (index, peak) in peaks.iter().enumerate() {
            ensure!(
                peak.weight.is_finite() && peak.weight >= 0.0,
                "{path}.peaks[{index}].weight must be a finite number >= 0, got {}",
                peak.weight
            );
            total += peak.weight;
            check_distribution(&peak.distribution, &format!("{path}.peaks[{index}]"))?;
        }
        ensure!(
            total > 0.0,
            "{path}.peaks weights must sum to a positive value"
        );
    }
    if let Some(points) = &distribution.points {
        ensure!(
            !points.is_empty(),
            "{path}.points requires at least 1 point"
        );
        for (index, point) in points.iter().enumerate() {
            ensure!(
                point.value.is_finite(),
                "{path}.points[{index}].value must be finite, got {}",
                point.value
            );
            ensure!(
                point.weight.is_finite() && point.weight > 0.0,
                "{path}.points[{index}].weight must be a finite number > 0, got {}",
                point.weight
            );
        }
    }
    Ok(())
}

/// Reject an explicit Weka nested-timestamp basis outside Weka scope, and any
/// spelling outside the closed `auto|absolute|relative` set. An unset basis is
/// the corpus-wide auto heuristic and needs no scope check.
fn validate_weka_nested_timestamp_basis(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let basis = match dataset {
            Dataset::File(file) => file.weka_nested_timestamp_basis.as_deref(),
            Dataset::Public(public) => public.weka_nested_timestamp_basis.as_deref(),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
        };
        let Some(basis) = basis else { continue };
        ensure!(
            matches!(basis, "auto" | "absolute" | "relative"),
            "weka_nested_timestamp_basis must be 'auto', 'absolute', or 'relative'; got {basis:?}"
        );
        match dataset {
            Dataset::File(file) => {
                ensure!(
                    matches!(
                        file.format.as_deref(),
                        Some("weka_trace") | Some("single_turn")
                    ),
                    "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies \
                     to Weka traces; got format {}.",
                    file.format.as_deref().unwrap_or("None")
                );
            }
            Dataset::Public(public) => {
                ensure!(
                    public.name.to_lowercase().contains("weka"),
                    "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies \
                     to Weka public datasets; got dataset {}.",
                    public.name
                );
            }
            // These carry no basis, so the `continue` above already skipped them.
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => {}
        }
    }
    Ok(())
}

fn validate_system_idle_gap_cap(cfg: &BenchmarkConfig) -> Result<()> {
    use crate::config::model::workload_kind::{WorkloadKind, workload_kind};

    if let Some(cap) = cfg.system_idle_gap_cap_seconds {
        ensure!(
            cap.is_finite() && cap >= 0.0,
            "--system-idle-gap-cap-seconds must be finite and non-negative"
        );
        let kind = workload_kind(cfg);
        // File formats are resolved by the runtime after source-neutral validation.
        let needs_format_resolution = kind == WorkloadKind::Scheduled
            && matches!(cfg.datasets.as_deref(), Some([Dataset::File(file)]) if file.format.is_none());
        ensure!(
            kind == WorkloadKind::Graph
                || needs_format_resolution
                || (kind == WorkloadKind::Scheduled
                    && crate::config::model::workload_kind::scheduled_agentic_replay_consumes_idle_cap(
                        cfg
                    )),
            "--system-idle-gap-cap-seconds requires a graph replay dataset or scheduled agentic_replay phase"
        );
    }
    Ok(())
}

fn uses_trajectory_replay_engine(cfg: &BenchmarkConfig) -> Result<bool> {
    crate::config::model::workload_kind::resolve_replay_engine(cfg)
        .map(|engine| engine.is_trajectory())
        .map_err(anyhow::Error::msg)
}

/// Whether a graph-input config executes on the trajectory replay engine,
/// through the same resolution the runtime uses.
fn selects_trajectory_engine(cfg: &BenchmarkConfig) -> Result<bool> {
    crate::config::model::workload_kind::selects_trajectory_replay_engine(cfg)
        .map_err(anyhow::Error::msg)
}

/// Validate WEKA policies before source loading or execution on either arm.
fn validate_weka_replay_options(cfg: &BenchmarkConfig) -> Result<()> {
    // The trajectory replay engine lowers to agentic lanes and cannot reproduce a
    // recorded per-request schedule. An *unset* engine selector on a
    // fixed-schedule WEKA run resolves to the graph arm
    // (`ReplayEngine::resolve_for_run`), so this refusal only fires for an
    // explicit `--replay-engine trajectory` (or a trajectory run that authored a
    // fixed-schedule warmup, which the engine cannot honor either). Refuse at
    // static admission instead of failing mid-run; the runtime lowering
    // (`lower_legacy_agentic`) keeps the same guard.
    if selects_trajectory_engine(cfg)? {
        ensure!(
            !cfg.phases
                .as_deref()
                .unwrap_or_default()
                .iter()
                .any(|phase| matches!(phase.kind, PhaseKind::FixedSchedule { .. })),
            "the trajectory replay engine (--replay-engine trajectory) cannot honor a fixed_schedule phase; its \
             agentic lane scheduling would silently replay the recorded schedule as lanes. Pass \
             --no-fixed-schedule or use a timing mode the trajectory replay engine supports"
        );
    }
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let (options, synthesis) = match dataset {
            Dataset::File(file) if file.format.as_deref() == Some("weka_trace") => {
                (&file.options, file.synthesis.as_ref())
            }
            Dataset::Public(public) if public.format == "weka_trace" => {
                (&public.options, public.synthesis.as_ref())
            }
            _ => continue,
        };
        // Both replay engines accept `--ignore-trace-delays`. The graph arm
        // suppresses edge delays; ordinary trajectory reconstruction nulls
        // timestamp/delay/api_time while retaining spawn/join metadata. Under
        // fixed schedule the graph arm keeps the recorded absolute offsets.
        for name in options.keys() {
            ensure!(
                name == "inter_turn_delay_cap_seconds"
                    || (matches!(dataset, Dataset::Public(_)) && name == "max_conversations"),
                "unsupported WEKA loader option {name:?}; use synthesis.use_think_time_only for think-time replay, or options.inter_turn_delay_cap_seconds for a per-turn cap"
            );
        }
        if let Some(value) = options.get("inter_turn_delay_cap_seconds") {
            ensure!(
                value.is_null()
                    || value
                        .as_f64()
                        .is_some_and(|cap| cap.is_finite() && cap >= 0.0),
                "--inter-turn-delay-cap-seconds (inter_turn_delay_cap_seconds) value {value} is outside the finite non-negative range [0, f64::MAX]"
            );
        }
        if let Some(synthesis) = synthesis {
            ensure!(
                synthesis
                    .get("max_isl")
                    .is_none_or(serde_json::Value::is_null),
                "native WEKA replay does not support --synthesis-max-isl (synthesis.max_isl) on either semantics arm; remove it or use --max-context-length to filter whole traces by peak input-plus-output length"
            );
            let think_time_only = synthesis
                .get("use_think_time_only")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            ensure!(
                !(cfg.ignore_trace_delays && think_time_only),
                "--ignore-trace-delays and --use-think-time-only are mutually exclusive"
            );
        }
    }
    Ok(())
}

/// Whether the format token resolves to the `random_pool` loader.
fn is_random_pool_format(format: Option<&str>) -> bool {
    format
        .is_some_and(|format| RegistryId::new(format).is_ok_and(|id| id.as_str() == "random_pool"))
}

/// File formats whose inline `records` is one JSON object document rather
/// than a row list: `aiperf_trace` decodes a single `aiperf.trace.v1` document
/// (`aiperf_workloads::graph::aiperf_trace`) and `otel_genai` a single
/// OTLP/GenAI document (`aiperf_workloads::input::graph_input`).
/// Both are native-only formats — the pinned oracle's loader registry (ai-dynamo/aiperf @ 62510dc2b) has
/// neither — so
/// the oracle's multi-pool restriction has no counterpart to preserve for
/// them and must not reject their object documents.
const OBJECT_DOCUMENT_FORMATS: [&str; 2] = ["aiperf_trace", "otel_genai"];

/// Whether the format token names a native object-document format.
fn is_object_document_format(format: Option<&str>) -> bool {
    format.is_some_and(|format| {
        RegistryId::new(format).is_ok_and(|id| OBJECT_DOCUMENT_FORMATS.contains(&id.as_str()))
    })
}

/// The oracle's `FileDataset._validate_source_xor` (pinned ai-dynamo/aiperf @ 62510dc2b): a file dataset
/// carries exactly one source — `path` or `records`, never both and never
/// neither — and a `records` dict-of-lists (multi-pool) is valid only for
/// `format: random_pool`. Pool/record non-emptiness itself is
/// [`validate_dataset_bounds`]. An unset format is no refuge for a pools map:
/// content auto-detection cannot resolve one to `random_pool` (the loader's
/// `can_load` requires a directory path or a single record carrying
/// `type: random_pool`, `aiperf_workloads::dataset::loaders::random_pool`), so
/// the oracle's default-`single_turn` rejection and the native auto-detect
/// outcome coincide — fail here instead of at load. Native object-document
/// formats ([`OBJECT_DOCUMENT_FORMATS`]) take their single object `records`
/// through the same member; the oracle rule never covered them.
fn validate_file_dataset_source(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        let path_set = file.path.is_some();
        let records_set = file.records.is_some();
        ensure!(
            path_set != records_set,
            "dataset requires exactly one source: set either `path` (load from \
             disk) or `records` (embed in the config); got path={} and records={}",
            if path_set { "set" } else { "unset" },
            if records_set { "set" } else { "unset" },
        );
        if !is_random_pool_format(file.format.as_deref())
            && !is_object_document_format(file.format.as_deref())
            && let Some(serde_json::Value::Object(_)) = file
                .records_value()
                .context("dataset.records must decode within the JSON number domain")?
        {
            bail!(
                "dataset.records as a dict-of-lists (multi-pool) is only valid \
                 for format: random_pool; got format: {}",
                file.format.as_deref().unwrap_or("None")
            );
        }
    }
    Ok(())
}

/// Return the oracle's ordered Baseten extra-input collision diagnostic.
///
/// `BasetenTraceDatasetLoader._reject_extra_input_collisions`
/// (`dataset/loader/baseten_trace.py:325-352`) injects `min_tokens` (unless
/// `force_min_tokens` is off) and `hash_ids`/`block_size` (unless
/// `omit_kv_hints` is on) per turn, overwriting endpoint-level extras of the
/// same names. Config validation and post-detection loader validation share
/// this key/flag/diagnostic table; `max_tokens` remains unguarded because the
/// authored value wins. `contains_extra` abstracts the config's JSON object and
/// the loader's owned key set without copying either one's values.
pub fn baseten_extra_input_collision_message(
    contains_extra: impl Fn(&str) -> bool,
    force_min_tokens: bool,
    omit_kv_hints: bool,
) -> Option<String> {
    let collisions = [
        ("min_tokens", "--no-force-min-tokens", force_min_tokens),
        ("hash_ids", "--omit-kv-hints", !omit_kv_hints),
        ("block_size", "--omit-kv-hints", !omit_kv_hints),
    ]
    .into_iter()
    .filter(|(key, _, injected)| *injected && contains_extra(key))
    .map(|(key, flag, _)| {
        format!(
            "--extra-inputs {key} is overwritten per-turn by the baseten_trace \
             loader; pass {flag} to send your value instead"
        )
    })
    .collect::<Vec<_>>();
    (!collisions.is_empty()).then(|| collisions.join("; "))
}

/// Reject explicit-format Baseten collisions during config validation.
fn validate_baseten_extra_collisions(
    cfg: &BenchmarkConfig,
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    let extra = &endpoint.extra;
    let flag = |key: &str, default: bool| {
        options
            .get(key)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(default)
    };
    if let Some(message) = baseten_extra_input_collision_message(
        |key| extra.contains_key(key),
        flag("force_min_tokens", true),
        flag("omit_kv_hints", false),
    ) {
        bail!(message);
    }
    Ok(())
}

/// The oracle's typed bounds on the file/public replay knobs (pinned ai-dynamo/aiperf @ 62510dc2b):
/// `trace_session_sample_ratio` is `Field(gt=0.0, le=1.0)`,
/// `inter_turn_delay_cap_seconds` `ge=0.0`,
/// `max_idle_gap_cap_seconds` `gt=0.0`, and `replay_speedup`
/// `gt=0.0`; the per-modality batch sizes are `Field(ge=0)`
/// integers accepted only for `format: random_pool`. The CLI canonical
/// declarations type these knobs for authored
/// runs, so a violation can only arrive through the open `options` bag on the
/// protocol-v2 wire or a programmatically built config; this
/// source-independent pass refuses them at the shared typed boundary, ahead
/// of the baseten loader's load-time checks
/// (`aiperf_workloads::dataset::baseten`). The `weka_trace` options-bag
/// allowlist ([`validate_weka_replay_options`], which runs first) already
/// refuses every key here except `inter_turn_delay_cap_seconds`, whose bound
/// it owns for Weka formats.
fn validate_dataset_replay_options(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let (options, format) = match dataset {
            Dataset::File(file) => (&file.options, file.format.as_deref()),
            Dataset::Public(public) => (&public.options, Some(public.format.as_str())),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => continue,
        };
        // Every bound below treats an explicit `null` as absent, matching the
        // oracle's `X | None = None` fields and the Weka twin's null tolerance.
        if let Some(value) = options
            .get("trace_session_sample_ratio")
            .filter(|value| !value.is_null())
        {
            ensure!(
                value
                    .as_f64()
                    .is_some_and(|ratio| ratio.is_finite() && ratio > 0.0 && ratio <= 1.0),
                "dataset.options.trace_session_sample_ratio must be a finite number in (0, 1]; got {value}"
            );
        }
        if let Some(value) = options
            .get("max_idle_gap_cap_seconds")
            .filter(|value| !value.is_null())
        {
            ensure!(
                value
                    .as_f64()
                    .is_some_and(|cap| cap.is_finite() && cap > 0.0),
                "dataset.options.max_idle_gap_cap_seconds must be a finite number greater than 0; got {value}"
            );
        }
        if let Some(value) = options
            .get("replay_speedup")
            .filter(|value| !value.is_null())
        {
            ensure!(
                value
                    .as_f64()
                    .is_some_and(|speedup| speedup.is_finite() && speedup > 0.0),
                "dataset.options.replay_speedup must be a finite number greater than 0; got {value}"
            );
        }
        // `validate_weka_replay_options` owns the inter-turn cap bound for
        // Weka formats; the oracle's `ge=0.0` field rule binds corpus-wide,
        // so every other format is bounded here.
        if format != Some("weka_trace")
            && let Some(value) = options.get("inter_turn_delay_cap_seconds")
        {
            ensure!(
                value.is_null()
                    || value
                        .as_f64()
                        .is_some_and(|cap| cap.is_finite() && cap >= 0.0),
                "dataset.options.inter_turn_delay_cap_seconds value {value} is outside the finite non-negative range [0, f64::MAX]"
            );
        }
        if format == Some("baseten_trace") {
            validate_baseten_extra_collisions(cfg, options)?;
        }
        // Both open-loop flags are non-nullable booleans in the oracle: an
        // authored non-boolean (including explicit `null`) is rejected rather
        // than read as the default.
        for key in ["open_loop_replay", "open_loop_strict"] {
            if let Some(value) = options.get(key) {
                ensure!(
                    value.is_boolean(),
                    "dataset.options.{key} must be a boolean; got {value}"
                );
            }
        }
        if options
            .get("open_loop_strict")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
        {
            ensure!(
                options
                    .get("open_loop_replay")
                    .and_then(serde_json::Value::as_bool)
                    != Some(false),
                "dataset.options.open_loop_strict requires open-loop replay; remove \
                 open_loop_replay: false (or drop open_loop_strict)"
            );
        }
        let Dataset::File(file) = dataset else {
            continue;
        };
        let batch_keys = [
            "text_batch_size",
            "image_batch_size",
            "audio_batch_size",
            "video_batch_size",
        ];
        let authored: Vec<&str> = batch_keys
            .iter()
            .filter(|key| {
                file.options
                    .get(**key)
                    .is_some_and(|value| !value.is_null())
            })
            .copied()
            .collect();
        for key in &authored {
            ensure!(
                file.options[*key].as_u64().is_some(),
                "dataset.options.{key} must be a non-negative integer; got {}",
                file.options[*key]
            );
        }
        // The oracle rejects the batch sizes on every non-`random_pool`
        // format, including its `single_turn` default; natively an unset
        // format is content-auto-detected (a pool directory needs no `type`
        // marker, `aiperf_workloads::dataset::loaders::random_pool`), so only
        // an explicit non-`random_pool` format is provably unsupported.
        if !authored.is_empty() && file.format.is_some() {
            ensure!(
                is_random_pool_format(file.format.as_deref()),
                "dataset.options.{} are rejected on formats other than \
                 random_pool; got format: {}",
                authored.join(", "),
                file.format.as_deref().unwrap_or("None")
            );
        }
    }
    Ok(())
}

/// The oracle's trace-synthesis field bounds and trace-delay flag
/// exclusivity (pinned ai-dynamo/aiperf @ 62510dc2b): `SynthesisConfig`
/// carries `speedup_ratio`/`prefix_len_multiplier`/`prompt_len_multiplier`
/// `Field(gt=0.0)`, `output_len_multiplier` `Field(ge=0.0)`,
/// `prefix_root_multiplier`/`max_isl`/`max_osl` `Field(ge=1)`; the
/// dataset-level `trace_idle_gap_cap_seconds` is `Field(ge=0.0)` and
/// `max_context_length` is `Field(ge=1)`. Both bind on
/// the file and the public variant's `synthesis` bag. The CLI synthesis
/// options are typed but carry no domain validators, so a nonpositive
/// multiplier could otherwise reach preparation; the engine's
/// `TraceSynthesisSpec` decode owns only structural shape and the trajectory
/// window (`aiperf_workloads::input::dataset_input`).
///
/// `_validate_trace_delay_exclusivity` rejects
/// `ignore_trace_delays` combined with `use_think_time_only` on every file
/// and public dataset regardless of format; the Weka-scoped twin in
/// [`validate_weka_replay_options`] runs first and reports the same
/// diagnostic for Weka formats.
fn validate_trace_synthesis_bounds(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let synthesis = match dataset {
            Dataset::File(file) => file.synthesis.as_ref(),
            Dataset::Public(public) => public.synthesis.as_ref(),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
        };
        let Some(synthesis) = synthesis else { continue };
        let Some(fields) = synthesis.as_object() else {
            bail!("dataset.synthesis must be an object; got {synthesis}");
        };
        // Nullability follows the oracle fields: only the `X | None` members
        // (`max_isl`/`max_osl`, `max_context_length`, `allow_dataset_wrap`
        // and `trace_idle_gap_cap_seconds`) treat explicit `null` as absent.
        // Multipliers and `use_think_time_only` remain non-nullable.
        let nullable = |key: &str| fields.get(key).filter(|value| !value.is_null());
        if let Some(value) = fields.get("use_think_time_only") {
            ensure!(
                value.is_boolean(),
                "dataset.synthesis.use_think_time_only must be a boolean; got {value}"
            );
            ensure!(
                !(cfg.ignore_trace_delays && value.as_bool() == Some(true)),
                "--ignore-trace-delays and --use-think-time-only are mutually exclusive"
            );
        }
        if let Some(value) = nullable("allow_dataset_wrap") {
            ensure!(
                value.is_boolean(),
                "dataset.synthesis.allow_dataset_wrap must be a boolean; got {value}"
            );
        }
        for key in [
            "speedup_ratio",
            "prefix_len_multiplier",
            "prompt_len_multiplier",
        ] {
            if let Some(value) = fields.get(key) {
                ensure!(
                    value
                        .as_f64()
                        .is_some_and(|multiplier| multiplier.is_finite() && multiplier > 0.0),
                    "dataset.synthesis.{key} must be a finite number greater than 0; got {value}"
                );
            }
        }
        if let Some(value) = fields.get("output_len_multiplier") {
            ensure!(
                value
                    .as_f64()
                    .is_some_and(|multiplier| multiplier.is_finite() && multiplier >= 0.0),
                "dataset.synthesis.output_len_multiplier must be a finite number greater than or equal to 0; got {value}"
            );
        }
        if let Some(value) = nullable("idle_gap_cap_seconds") {
            ensure!(
                value
                    .as_f64()
                    .is_some_and(|cap| cap.is_finite() && cap >= 0.0),
                "dataset.synthesis.idle_gap_cap_seconds must be a finite number greater than or equal to 0; got {value}"
            );
        }
        if let Some(value) = fields.get("prefix_root_multiplier") {
            ensure!(
                value.as_u64().is_some_and(|bound| bound >= 1),
                "dataset.synthesis.prefix_root_multiplier must be an integer at least 1; got {value}"
            );
        }
        for key in ["max_isl", "max_osl", "max_context_length"] {
            if let Some(value) = nullable(key) {
                ensure!(
                    value.as_u64().is_some_and(|bound| bound >= 1),
                    "dataset.synthesis.{key} must be an integer at least 1; got {value}"
                );
            }
        }
    }
    Ok(())
}

/// Reject an unrecognized `AIPERF_DATASET_HF_ROUTE` value at config
/// validation, before any dataset is fetched.
///
/// The selector is a process-level operator opt-in rather than an authored
/// config field, so it is validated here instead of by a field rule. Failing
/// here means a typo cannot silently keep the Viewer route through a long
/// acquisition and surface only after the fetch.
fn validate_hf_route() -> Result<()> {
    crate::config::model::dataset::hf_route_from_env()
        .map(|_| ())
        .map_err(|error| anyhow::anyhow!(error.to_string()))
}

/// Pure form over an already-read value, so the rejection is testable without
/// mutating process-global state.
#[cfg(test)]
fn validate_hf_route_value(raw: Option<&str>) -> Result<()> {
    crate::config::model::dataset::resolve_hf_route(raw)
        .map(|_| ())
        .map_err(|error| anyhow::anyhow!(error.to_string()))
}

/// The oracle's public-dataset source invariants (pinned ai-dynamo/aiperf @ 62510dc2b): `name` is
/// `Field(min_length=1)` (`_DatasetName`), and `_validate_weka_hf`
/// requires `dataset: weka_hf` to carry a non-empty
/// `hf_weka_dataset` repo. The authoring layer pairs `--hf-weka-dataset` with
/// `weka_hf` and stores the repo as `source.dataset`
/// (`aiperf_workloads::resolve::options::canonical_options::dataset`); this pass refuses
/// a wire/programmatic `weka_hf` whose repo coordinate is absent or blank.
fn validate_public_dataset_source(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::Public(public) = dataset else {
            continue;
        };
        ensure!(!public.name.is_empty(), "dataset.name must not be empty");
        if public_catalog::normalize_name(&public.name) == "weka_hf" {
            let repo = public
                .source
                .get("dataset")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .unwrap_or_default();
            ensure!(
                !repo.is_empty(),
                "public dataset weka_hf (--public-dataset weka_hf) requires a \
                 non-empty source.dataset HuggingFace repo (--hf-weka-dataset)"
            );
        }
        if public_catalog::normalize_name(&public.name) == "mooncake_hf" {
            let repo = public
                .source
                .get("dataset")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .unwrap_or_default();
            ensure!(
                !repo.is_empty(),
                "dataset mooncake_hf (--public-dataset mooncake_hf) requires a \
                 non-empty hf_mooncake_dataset (--hf-mooncake-dataset) HuggingFace repo"
            );
        }
    }
    Ok(())
}

/// Oracle `validate_hf_mooncake_replay`: a `mooncake_hf` run replays recorded
/// chat trajectories, so it requires the chat endpoint, rejects a
/// `fixed_schedule` phase (the corpus carries no timing), and refuses
/// extra-input keys that would overwrite the assembled request.
///
/// The gates are a property of the loader, not of the catalog: a file dataset
/// that selects `format: mooncake_hf` replays the same trajectories, so it is
/// gated identically.
fn validate_hf_mooncake_replay(cfg: &BenchmarkConfig) -> Result<()> {
    let is_mooncake_hf = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .is_some_and(|dataset| match dataset {
            Dataset::Public(public) => {
                public_catalog::normalize_name(&public.name) == "mooncake_hf"
            }
            Dataset::File(file) => file.format.as_deref() == Some("mooncake_hf"),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => false,
        });
    if !is_mooncake_hf {
        return Ok(());
    }
    // The phase gate is a dataset property, not an endpoint property: the
    // oracle rejects a `fixed_schedule` phase even when no endpoint is
    // authored, so it runs before the endpoint early-return.
    for phase in phases(cfg) {
        ensure!(
            !matches!(phase.kind, PhaseKind::FixedSchedule { .. }),
            "mooncake_hf has no recorded timing; use concurrency or request-rate, \
             not --fixed-schedule"
        );
    }
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    ensure!(
        endpoint.endpoint_type.0 == "chat",
        "mooncake_hf requires --endpoint-type chat"
    );
    let mut collisions: Vec<&str> = ["messages", "input", "model", "tools"]
        .into_iter()
        .filter(|key| endpoint.extra.contains_key(*key))
        .collect();
    if !collisions.is_empty() {
        collisions.sort_unstable();
        // The oracle renders `sorted(keys)` as a Python list of single-quoted
        // strings; `{:?}` would print a Rust debug list with double quotes.
        let rendered: Vec<String> = collisions.iter().map(|key| format!("'{key}'")).collect();
        bail!(
            "mooncake_hf: --extra-inputs must not override [{}]",
            rendered.join(", ")
        );
    }
    Ok(())
}

/// Refuse composition-only controls on built-in graph replay formats.
///
/// Graph replay has no context-mode or media-prefetch stage. Refuse those
/// active controls once a built-in graph format is known. CLI path
/// canonicalization and omitted-format source probing can precede validation.
/// An unresolved format keeps the adapter-level backstop; default-false
/// prefetch remains inactive.
///
/// A verbatim `system_prompt` is NOT refused: the oracle injects it onto every
/// conversation (`dataset/composer/base.py` `_inject_custom_system_prompt`) and
/// has no graph-format exclusion, and the native graph executor carries it as
/// the endpoint-level conversation system message (prepended ahead of any
/// authored `raw_system` blocks), so it is not a composition control.
fn validate_graph_replay_composition_controls(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let (format, context_mode, prefetch_media_urls) = match dataset {
            Dataset::File(file) => (
                file.format.as_deref(),
                file.context_mode.is_some(),
                file.prefetch_media_urls,
            ),
            Dataset::Public(public) => (
                Some(public.format.as_str()),
                public.context_mode.is_some(),
                public.prefetch_media_urls,
            ),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => continue,
        };
        let Some(format) = format else { continue };
        if !is_builtin_graph_format(format) {
            continue;
        }
        for (field, present) in [
            ("context_mode", context_mode),
            ("prefetch_media_urls", prefetch_media_urls),
        ] {
            ensure!(
                !present,
                "{field} is not supported by graph replay format {format:?}: graph inputs \
                 replay authored prompts and media references as recorded; remove the field"
            );
        }
    }
    Ok(())
}

/// Reject `--ignore-trace-delays` for public and local h_cua_perf datasets.
///
/// Oracle: `HCuaPerfDatasetLoader.__init__` raises for it
/// (pinned ai-dynamo/aiperf @ 30e1005d6) because the loader's delay handling
/// is the Mooncake replay path, not the Weka strip; the message is the
/// oracle's, with the native
/// `--inter-turn-delay-cap-seconds 0` remedy. Runs at config validation
/// (before any fetch) rather than at loader construction, which is where the
/// oracle raises.
fn validate_h_cua_perf_trace_delay_flags(cfg: &BenchmarkConfig) -> Result<()> {
    if !cfg.ignore_trace_delays {
        return Ok(());
    }
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let is_h_cua_perf = match dataset {
            Dataset::Public(public) => public_catalog::normalize_name(&public.name) == "h_cua_perf",
            Dataset::File(file) => file.format.as_deref().is_some_and(is_h_cua_perf_format),
            _ => false,
        };
        if is_h_cua_perf {
            bail!(
                "HCuaPerf: --ignore-trace-delays applies to the Weka loaders only; use \
                 --inter-turn-delay-cap-seconds 0 to send each session's turns back to back"
            );
        }
    }
    Ok(())
}

/// Reject `max_context_length` outside the recorded Weka-style trace scope.
/// Only the recorded trace compilers consume the value (a recorded peak
/// prompt+output filter-then-cap at load): `weka_trace` and `tracelab`
/// through graph-weka-trace (`aiperf_workloads::graph::weka_trace`,
/// and `tracelab.rs`, which calls the same `compile_weka_trace_input_with_source`)
/// and `dynamo_trace` through graph-dynamo-trace
/// (`aiperf_workloads::graph::dynamo_trace`, select_trees), all fed from
/// `graph_input::prepare_recorded_*`
/// (`aiperf_workloads::input::graph_input`, `prepare_recorded_file` and
/// `prepare_recorded_public`). On every other format
/// the value reaches no loader, so accepting it silently hides an authoring error.
///
/// Oracle: `FileDataset._validate_max_context_length_weka_only`
/// (pinned ai-dynamo/aiperf @ 62510dc2b) accepts only
/// `weka_trace`/`single_turn` file formats and rejects the rest naming the
/// format.
///
/// The public arm is **stricter than the oracle, and that is not a divergence**.
/// The oracle's public `PublicDataset` has no `format` field at all — its
/// `dataset` is a closed registry enum and the loader comes from that key — so a
/// "weka" name is a sound proxy there: every weka-named oracle registry entry
/// maps to the Weka loader. Natively `format` is decoupled from `name`, so the
/// name alone is not proof that the selected compiler reads the value, and the
/// public arm additionally requires a consuming format. Its set is narrower than
/// the file arm's: `dynamo_trace` reads the cap but its adapter rejects every
/// public source, so only `weka_trace` and `tracelab` are public-consuming.
/// Every weka-named catalog
/// entry carries `format: weka_trace`, so no oracle-expressible config changes
/// behaviour; the extra refusal only reaches native-only shapes (an authored
/// `format`/`source`/`options`, or an external protocol-v2 run).
/// `single_turn` — and natively an unset format — stays accepted because a
/// file Weka trace is content-auto-detected and arrives under that default
/// (the oracle's format field defaults to `single_turn`); the value is then
/// inert, since native detection never routes `single_turn`/unset to a graph
/// compiler (`aiperf_workloads::dataset::loaders::registry`), matching the
/// oracle's "loader ignores the field" tolerance. `tracelab`/`dynamo_trace` are
/// accepted as native-consuming formats: the oracle's tracelab loader reads
/// the field but its model validator rejects the combination before load, so
/// no oracle-reachable contract changes. The CLI-side `--max-context-length`
/// gate stays stricter, like the oracle converter (`_apply_max_context_length`).
fn validate_max_context_length_scope(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let synthesis = match dataset {
            Dataset::File(file) => file.synthesis.as_ref(),
            Dataset::Public(public) => public.synthesis.as_ref(),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
        };
        let Some(synthesis) = synthesis else { continue };
        // An explicit `null` is the oracle's `None` and skips the scope check
        // rather than tripping it.
        if synthesis
            .get("max_context_length")
            .is_none_or(serde_json::Value::is_null)
        {
            continue;
        }
        match dataset {
            Dataset::File(file) => {
                ensure!(
                    matches!(
                        file.format.as_deref(),
                        Some("weka_trace")
                            | Some("single_turn")
                            | Some("tracelab")
                            | Some("dynamo_trace")
                            | None
                    ),
                    "max_context_length (--max-context-length) is only consumed by the \
                     recorded Weka-style trace compilers (format weka_trace, tracelab, or \
                     dynamo_trace); got format {}. It filters by recorded peak \
                     prompt+output length at load time.",
                    file.format.as_deref().unwrap_or("None")
                );
            }
            Dataset::Public(public) => {
                // The oracle's public rule gates on a "weka" dataset name, which
                // is only a proxy for "this is a recorded trace corpus". The
                // compiler that actually runs is selected by `format`, and only
                // the recorded Weka-style compilers read the cap. Keep the name
                // refusal (oracle parity) and additionally require a consuming
                // format: a public dataset named like a Weka corpus but routed
                // to a format that ignores the value (`aiperf_trace`, `dag_jsonl`,
                // ...) would otherwise accept it silently and drop the filter.
                ensure!(
                    public.name.to_lowercase().contains("weka"),
                    "max_context_length (--max-context-length) is only consumed by the \
                     recorded Weka trace compilers; got dataset {}. It filters by \
                     recorded peak prompt+output length at load time.",
                    public.name
                );
                // The public arm's consuming set is narrower than the file
                // arm's: `dynamo_trace`'s adapter rejects every public source
                // outright ("dynamo_trace does not support public dataset
                // sources"), so listing it here would advertise a combination
                // the runtime refuses. `weka_trace` and `tracelab` are the only
                // formats a public dataset can select that also read the cap.
                ensure!(
                    matches!(public.format.as_str(), "weka_trace" | "tracelab"),
                    "max_context_length (--max-context-length) is only consumed by the \
                     recorded Weka-style trace compilers a public dataset can select \
                     (format weka_trace or tracelab); got public dataset {} with format {}. \
                     It filters by recorded peak prompt+output length at load time.",
                    public.name,
                    public.format
                );
            }
            // These carry no synthesis block, so the `continue` above already
            // skipped them.
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => {}
        }
    }
    Ok(())
}

/// User-centric phase constraints: the `rate_series` and per-user budget
/// checks retain Python `UserCentricPhase.validate_user_centric_constraints`
/// order and diagnostics. The targetless-prefill-ramp refusal is native-only;
/// the oracle accepts and ignores an orphan ramp.
///
/// `prefill_concurrency` is accepted here: the native user-centric
/// workload owns a per-phase prefill admission pool, acquired on every turn and
/// released at first token (canonical oracle citation: the scheduling spec's
/// user-centric section).
///
/// Targeted `prefill_ramp` applies to this same admission pool. The oracle also
/// applies it without a phase-shape gate; native honors the authored ramp
/// strategy rather than the oracle's
/// hard-coded linear strategy.
fn validate_user_centric_constraints(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let PhaseKind::UserCentric { users, .. } = phase.kind else {
            continue;
        };
        let name = &phase.common.name;
        if phase.common.rate_series.is_some() {
            bail!("user-centric phases do not support rate_series");
        }
        if phase.common.prefill_ramp.is_some() && phase.common.prefill_concurrency.is_none() {
            bail!("user-centric prefill_ramp requires prefill_concurrency");
        }
        if phase.common.sessions.is_some_and(PhaseSessions::is_all) {
            bail!(
                "Phase '{name}': sessions: all (one full pass) is not supported for user-centric \
                 phases. Set sessions to a number >= users, or use a concurrency or request-rate \
                 phase for a full pass."
            );
        }
        if let Some(sessions) = phase.common.sessions.and_then(PhaseSessions::count)
            && sessions < u64::from(users)
        {
            bail!(
                "Phase '{name}': --num-sessions ({sessions}) must be >= --num-users ({users}). \
                 Each user needs at least one session."
            );
        }
        if let Some(requests) = phase.common.requests
            && requests < u64::from(users)
        {
            bail!(
                "Phase '{name}': --request-count ({requests}) must be >= --num-users ({users}). \
                 Each user needs at least one request."
            );
        }
    }
    Ok(())
}

/// Reject structurally invalid plugin IDs and plugin exporter selections that
/// no execution path consumes.
///
/// The serde `deserialize_with` hook already rejects a malformed ID authored on
/// the wire; repeating the check here also covers a config built in memory
/// (projection, tests, embedding callers) that never crosses a deserializer.
///
/// `export.plugin_exporters` has no capture-plan projection yet. Accepting a
/// non-empty list would produce a successful run that silently emits no such
/// artifact, so it is refused until the exporter dispatch path exists.
/// [`validate`] runs this on every prepared canonical run, so the refusal is
/// armed on the production ingress path.
pub fn validate_plugin_forms(cfg: &BenchmarkConfig) -> Result<()> {
    if let Some(Transport::Plugin { id, .. }) = cfg.transport.as_ref() {
        super::plugin_id::validate_plugin_id(id)
            .map_err(|e| anyhow::anyhow!("transport.id: {e}"))?;
    }
    if let Some(export) = cfg.export.as_ref() {
        for entry in &export.plugin_exporters {
            super::plugin_id::validate_plugin_id(&entry.id)
                .map_err(|e| anyhow::anyhow!("export.plugin_exporters[].id: {e}"))?;
        }
        if let Some(first) = export.plugin_exporters.first() {
            bail!(
                "export.plugin_exporters is not supported yet: no exporter dispatch path \
                 consumes it, so the configured exporter {:?} would be silently ignored; \
                 remove the entry",
                first.id
            );
        }
    }
    Ok(())
}

/// The phases list, or an empty slice when the section is absent.
fn phases(cfg: &BenchmarkConfig) -> &[Phase] {
    cfg.phases.as_deref().unwrap_or(&[])
}

/// Graph-source formats whose source supplies its own arrival pacing, so a
/// `source_paced` phase is legal with them and nothing else.
///
/// Today `generated_agent` alone. The
/// `generated_agent` adapter registers the format as a graph source in the same
/// change that adds it; the token is listed here so a `source_paced` phase
/// paired with any other dataset is refused before runtime.
const SOURCE_PACED_GRAPH_FORMATS: [&str; 1] = ["generated_agent"];

/// `source_paced` is legal only with a graph source that supplies its own
/// pacing; every other dataset refuses it before runtime, so the linear,
/// distributed-scheduled and sweep paths never reach it.
fn validate_source_paced(cfg: &BenchmarkConfig) -> Result<()> {
    if !phases(cfg)
        .iter()
        .any(|phase| matches!(phase.kind, PhaseKind::SourcePaced { .. }))
    {
        return Ok(());
    }
    let format = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(super::model::workload_kind::dataset_format_token);
    ensure!(
        format.is_some_and(|format| SOURCE_PACED_GRAPH_FORMATS.contains(&format)),
        "a source_paced phase is legal only with a source-paced graph dataset ({}), which sets \
         the arrival pace itself; this run's dataset is not one, so author a concurrency or \
         request-rate phase instead",
        SOURCE_PACED_GRAPH_FORMATS.join(", ")
    );
    Ok(())
}

/// Refuse a graph run whose authored shape the graph executor cannot honor.
///
/// The graph runtime enforces these at execution
/// (`validate_graph_request` and
/// `aiperf_workloads::graph::phase_runtime::validate_graph_phases`), so
/// static admission mirrors them: a graph config with a non-`round_robin`
/// model strategy, a `user_centric` phase, trace filtering or ramps on a
/// recorded fixed schedule, or a rate ramp on a phase that authors no rate is
/// refused before the run prepares. A static refusal must match what execution
/// enforces, so the config-checkable half of those execution guards lives here.
///
/// The rules apply only where the graph guards actually run. The trajectory WEKA
/// engine lowers to a `PreparedLinear` plan (`lower_legacy_agentic`), so
/// execution never calls `validate_graph_request` for it; refusing a shape the
/// trajectory arm executes would stop a working benchmark. The trajectory
/// lowering is therefore exempt.
///
/// This is a native-only rule with no oracle counterpart (the graph executor
/// is a greenfield port), so it runs beside [`validate_agent`] at the end of
/// [`validate`] and changes no ported rule's precedence.
fn validate_graph_execution_contract(cfg: &BenchmarkConfig) -> Result<()> {
    use super::model::models::ModelStrategy;
    use super::model::workload_kind::{WorkloadKind, workload_kind};

    if workload_kind(cfg) != WorkloadKind::Graph {
        return Ok(());
    }
    // `validate_graph_request` runs only for a direct graph plan
    // (`request.dataset.is_graph()`); the trajectory WEKA lowering produces a
    // `PreparedLinear` plan and bypasses every guard mirrored below.
    if selects_trajectory_engine(cfg)? {
        return Ok(());
    }
    if let Some(models) = cfg.models.as_ref() {
        ensure!(
            matches!(models.strategy, ModelStrategy::RoundRobin),
            "authored graph runs require round_robin model selection"
        );
    }
    for (index, phase) in phases(cfg).iter().enumerate() {
        ensure!(
            !matches!(phase.kind, PhaseKind::UserCentric { .. }),
            "graph phase {index} must use concurrency, poisson, gamma, constant, source_paced, \
             or fixed_schedule scheduling"
        );
        let common = &phase.common;
        // Warmup phases always drain before a seamless successor starts;
        // lane handoffs therefore follow the same acceptance rule as other
        // non-warmup transitions rather than a separate static refusal.
        // A recorded fixed schedule is its own arrival plan; the graph arm
        // anchors each root at its recorded offset, so an authored trace
        // filter or ramp would silently compete with the trace.
        if let PhaseKind::FixedSchedule {
            start_offset,
            end_offset,
            ..
        } = &phase.kind
        {
            ensure!(
                start_offset.is_none() && end_offset.is_none(),
                "graph phase {index} fixed_schedule start_offset/end_offset trace filtering is \
                 not supported on the graph arm; author the offsets on the dataset or remove them"
            );
            ensure!(
                phase.common.concurrency_ramp.is_none()
                    && phase.common.prefill_ramp.is_none()
                    && phase.common.rate_ramp.is_none(),
                "graph phase {index} fixed_schedule phases own their arrival timing and do not \
                 accept ramps"
            );
        }
        if common.concurrency_ramp.is_some() {
            let has_target = match &phase.kind {
                PhaseKind::Concurrency { .. } => true,
                PhaseKind::Poisson { concurrency, .. }
                | PhaseKind::NeymanScott { concurrency, .. }
                | PhaseKind::BartlettLewis { concurrency, .. }
                | PhaseKind::Cox { concurrency, .. }
                | PhaseKind::Gamma { concurrency, .. }
                | PhaseKind::Constant { concurrency, .. }
                | PhaseKind::UserCentric { concurrency, .. }
                | PhaseKind::FixedSchedule { concurrency, .. } => concurrency.is_some(),
                // A source-paced cap counts root streams, not request slots.
                PhaseKind::SourcePaced { .. } => false,
            };
            ensure!(
                has_target,
                "graph phase {index} concurrency_ramp requires a concurrency target"
            );
        }
        ensure!(
            common.prefill_ramp.is_none() || common.prefill_concurrency.is_some(),
            "graph phase {index} prefill_ramp requires prefill_concurrency"
        );
        // A ramp needs a rate to ramp. `concurrency`, `source_paced` and
        // `fixed_schedule` phases author none.
        if phase.common.rate_ramp.is_some() {
            ensure!(
                matches!(
                    phase.kind,
                    PhaseKind::Poisson { .. }
                        | PhaseKind::NeymanScott { .. }
                        | PhaseKind::BartlettLewis { .. }
                        | PhaseKind::Cox { .. }
                        | PhaseKind::Gamma { .. }
                        | PhaseKind::Constant { .. }
                ),
                "graph phase {index} rate_ramp requires a rate-controlled phase"
            );
        }
    }
    if phases(cfg)
        .iter()
        .any(|phase| matches!(phase.kind, PhaseKind::FixedSchedule { .. }))
    {
        let format = cfg
            .datasets
            .as_deref()
            .and_then(|datasets| datasets.first())
            .and_then(super::model::workload_kind::dataset_format_token)
            .unwrap_or_default();
        ensure!(
            super::model::workload_kind::format_honours_fixed_schedule(format),
            "graph fixed_schedule requires a format whose recorded starts are \
             absolute (weka_trace, tracelab, or a timestamped dag_jsonl); \
             {format:?} cannot honor a recorded timeline"
        );
        if format == "dag_jsonl" {
            // A dag_jsonl timestamp is replayed by a profiling fixed schedule
            // only; a warmup phase keeps the timestamps inert, so a warmup
            // authored as a fixed schedule would claim a recorded timeline it
            // never replays.
            for (index, phase) in phases(cfg).iter().enumerate() {
                ensure!(
                    !(matches!(phase.kind, PhaseKind::FixedSchedule { .. })
                        && semantic_phase_role(
                            &phase.common.name,
                            phase.common.kind,
                            phase.common.exclude_from_results,
                        ) == PhaseRole::Warmup),
                    "{DAG_WARMUP_FIXED_SCHEDULE_REFUSAL} (phase {index})"
                );
            }
            ensure!(
                cfg.runtime
                    .as_ref()
                    .is_none_or(|runtime| runtime.worker_groups <= 1),
                "{}",
                DAG_DISTRIBUTED_FIXED_SCHEDULE_REFUSAL
            );
        }
        if matches!(format, "weka_trace" | "tracelab") {
            // Static validation owns only the multi-group case it can prove
            // from the authored run. A one-group launcher still enforces
            // independent dispatch at controller admission, not here.
            let has_multiple_worker_groups = cfg
                .runtime
                .as_ref()
                .is_some_and(|runtime| runtime.worker_groups > 1);
            ensure!(
                !has_multiple_worker_groups
                    || crate::config::model::resolve_dispatch(cfg)
                        == crate::config::model::DispatchMode::Independent,
                "{GRAPH_DISTRIBUTED_FIXED_SCHEDULE_DISPATCH_REFUSAL}"
            );
        }
    }
    Ok(())
}

/// Refusal for a warmup `fixed_schedule` over `dag_jsonl`, whose recorded
/// timeline only a profiling fixed schedule replays.
pub const DAG_WARMUP_FIXED_SCHEDULE_REFUSAL: &str = "graph warmup fixed_schedule cannot replay a \
     dag_jsonl recorded timeline; only a profiling fixed_schedule phase replays its timestamps, \
     so author the warmup as a concurrency or rate phase";

/// Refusal for distributed `dag_jsonl` fixed schedules, whose phase-origin
/// replay has no shared epoch across worker groups.
pub const DAG_DISTRIBUTED_FIXED_SCHEDULE_REFUSAL: &str = "dag_jsonl fixed_schedule is unsupported \
     with worker_groups > 1: no shared phase epoch exists; run locally or with one worker group \
     and runtime.dispatch = independent, or choose a non-fixed phase";

/// Refusal for a recorded graph fixed schedule under centralized dispatch,
/// whose controller has no replay schedule to issue.
pub const GRAPH_DISTRIBUTED_FIXED_SCHEDULE_DISPATCH_REFUSAL: &str = "recorded graph fixed_schedule requires runtime.dispatch = independent when worker_groups > 1: \
     the controller has no graph replay schedule; use independent or run locally";

/// Refuse a recorded-agent playback output that spans worker groups.
///
/// Each worker group writes bundles to its own local filesystem and no
/// cross-group capture merge exists, so a single playback writer needs one
/// group. Execution refuses this in `execute_graph_native`; refuse it here too
/// so `config validate` cannot bless a run that fails after preparation.
///
/// Runs after the ported dataset rules so an invalid dataset keeps its
/// baseline first error instead of reporting this native-only refusal.
fn validate_graph_playback_output(cfg: &BenchmarkConfig) -> Result<()> {
    use super::model::workload_kind::{WorkloadKind, workload_kind};

    if workload_kind(cfg) != WorkloadKind::Graph {
        return Ok(());
    }
    let playback_output = cfg
        .datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|dataset| match dataset {
            Dataset::File(file) => file
                .graph
                .as_ref()
                .is_some_and(|graph| graph.playback_output.is_some()),
            _ => false,
        });
    if playback_output
        && cfg
            .runtime
            .as_ref()
            .is_some_and(|runtime| runtime.worker_groups > 1)
    {
        bail!(
            "dataset.graph.playback_output is incompatible with runtime.worker_groups > 1; \
             recorded-agent playback output requires one worker group"
        );
    }
    Ok(())
}

/// The `dataset.options` keys only the `generated_agent` adapter reads.
///
/// The one owner of the list: the CLI refuses the flags that write these keys
/// on another format (`FileOptionsOverlay::generated_agent_flag`, held to this
/// list by a test), and [`validate`] refuses the keys themselves, so a Config
/// v2 file, a Kubernetes CR or a hand-built `BenchmarkRun` that sets one on
/// another format cannot reach a reader that would act on it — the run
/// finalizer and the distributed controller read `plan_fidelity_gate` from any
/// dataset, and on a format with no plan the gate would pass vacuously or fail
/// spuriously.
pub const GENERATED_AGENT_OPTION_KEYS: [&str; 6] = [
    "harness_headers",
    "dynamo_session_final",
    "arrival_rate_scale",
    "plan_fidelity_gate",
    "salt",
    "execution_nonce",
];

/// Refuses a [`GENERATED_AGENT_OPTION_KEYS`] key on any dataset whose format
/// is not `generated_agent`, naming the dataset, its format and the key.
fn validate_generated_agent_option_keys(cfg: &BenchmarkConfig) -> Result<()> {
    for (index, dataset) in cfg
        .datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        let (format, options) = match dataset {
            Dataset::File(file) => (file.format.as_deref(), &file.options),
            Dataset::Public(public) => (Some(public.format.as_str()), &public.options),
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => continue,
        };
        if format == Some("generated_agent") {
            continue;
        }
        if let Some(key) = GENERATED_AGENT_OPTION_KEYS
            .iter()
            .find(|key| options.contains_key(**key))
        {
            bail!(
                "dataset[{index}] has format {:?}, which does not accept dataset.options.{key}: \
                 it is read only by a generated_agent dataset",
                format.unwrap_or("<unset>")
            );
        }
    }
    Ok(())
}

/// The run-shape refusals for a `generated_agent` dataset.
///
/// These are config-shape checks only; graph inspection (`graph validate`,
/// `explain`, `export-plan`) never builds a `BenchmarkConfig`, so it is
/// unaffected. Every phase must be `source_paced`, which also refuses an
/// authored `--request-rate`, because that authors a request-rate phase; an
/// authored `concurrency` on the `source_paced` phase is its stream-count
/// override, and both the CLI-only lowering and a `--config` run's
/// `--concurrency` overlay write that field. A warmup phase is `source_paced`
/// too, so the same check refuses `--warmup-concurrency` and
/// `--warmup-request-rate`, which author a concurrency or rate kind on the
/// warmup item; a `concurrency` written directly onto a `source_paced` warmup
/// phase is refused as well, because the override is scoped to the profiling
/// phase and a warmup tree keeps its profiling stream slot.
///
/// Multiple worker groups are accepted: each group plans only its
/// share of the trees and paces it locally, so an unset dispatch selector
/// resolves autonomous ([`crate::config::model::dispatch::is_distributed_source_paced`]).
/// An authored `centralized` selector is refused, because the controller's
/// issuer cannot reconstruct the source's pacing. A phase `sessions` or
/// `requests` bound is refused across groups too: the controller would slice
/// it by tree residue, while a streams profile partitions by stream slot and an
/// arrivals profile by planned arrival.
fn validate_generated_agent(cfg: &BenchmarkConfig) -> Result<()> {
    let is_generated_agent = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(super::model::workload_kind::dataset_format_token)
        == Some("generated_agent");
    if !is_generated_agent {
        return Ok(());
    }
    // `burst_phase_starts` collapses every lowered program's arrival offset to
    // zero (`collapse_graph_bundle_phase_start_offsets`), which would release
    // every planned tree at once and silently discard the profile's arrival
    // schedule and stream startup spacing. The CLI flag is already refused for
    // a non-trace dataset; this refuses the Config-v2 `burst_phase_starts` key,
    // which no CLI admission check sees.
    ensure!(
        cfg.burst_phase_starts != Some(true),
        "generated_agent refuses burst_phase_starts (--burst-phase-starts): it collapses every \
         planned tree's arrival offset to zero, which discards the profile's arrival schedule and \
         stream startup spacing; the profile's load section sets the pace"
    );
    let worker_groups = cfg
        .runtime
        .as_ref()
        .map_or(1, |runtime| runtime.worker_groups);
    if worker_groups > 1 {
        ensure!(
            cfg.runtime.as_ref().and_then(|runtime| runtime.dispatch)
                != Some(crate::config::model::DispatchMode::Centralized),
            "generated_agent across {worker_groups} worker groups refuses runtime.dispatch: \
             centralized: each worker group paces its share of the profile's plan locally, which \
             the controller's issuer cannot reconstruct; leave --dispatch unset"
        );
        for phase in phases(cfg) {
            ensure!(
                phase.common.sessions.is_none() && phase.common.requests.is_none(),
                "generated_agent across {worker_groups} worker groups refuses a sessions or \
                 requests bound on phase {:?}: the profile's load section sets the tree count, \
                 and worker groups partition the plan themselves (a streams profile by stream \
                 slot, an arrivals profile by planned arrival), which a phase bound sliced by \
                 tree residue would not match",
                phase.common.name
            );
        }
    }
    for phase in phases(cfg) {
        // The execution role, not the name/kind inference alone: a phase with
        // no kind and `exclude_from_results: true` executes as a warmup
        // (`semantic_phase_role`), so it is held to the same shape.
        let is_warmup = semantic_phase_role(
            &phase.common.name,
            phase.common.kind,
            phase.common.exclude_from_results,
        ) == PhaseRole::Warmup;
        ensure!(
            matches!(phase.kind, PhaseKind::SourcePaced { .. }),
            "generated_agent phase {:?} must be source_paced: the profile's load section sets \
             the pace, so {} are refused",
            phase.common.name,
            if is_warmup {
                "--warmup-concurrency, --warmup-request-rate and other phase kinds"
            } else {
                "--request-rate and other phase kinds (author the stream count as the \
                 source_paced phase's concurrency)"
            }
        );
        // A request count cannot be refused here: laziness comes from the
        // profile file's `[load]` section (duration only, no `num_sessions`),
        // which validation never reads. Phase preparation owns that refusal.
        // The `source_paced` concurrency is the profiling phase's stream-count
        // override and applies only to the profiling phase. A warmup tree keeps
        // its profiling stream slot, so a `concurrency` authored on the warmup
        // phase is `--warmup-concurrency` in config form. The check above refuses the
        // CLI lowering, which authors a *concurrency kind* on the warmup item;
        // this one refuses the same value written straight onto a
        // `source_paced` warmup phase, which the plan's concurrency readers
        // would otherwise take as the first override they see and apply to the
        // whole shared plan.
        ensure!(
            !is_warmup
                || !matches!(
                    phase.kind,
                    PhaseKind::SourcePaced {
                        concurrency: Some(_),
                        ..
                    }
                ),
            "generated_agent warmup phase {:?} refuses a concurrency: the source_paced \
             concurrency is the profiling phase's stream count, and a warmup tree keeps its \
             profiling stream slot, so --warmup-concurrency is refused for this source",
            phase.common.name
        );
        // A planned-abort node merges its own `abort_after_ms` with any phase
        // cancellation deadline and keeps the earlier of the two, so a policy
        // cancellation can be the one that fires. At the record layer the two
        // are indistinguishable -- both settle the row as an errored
        // `RequestCancellationError`/499 -- so a planned-abort row would report
        // the policy's cancellation as the plan's and drop a real failure from
        // the error summary. Refuse the combination rather than misattribute
        // it, as the `agent:` block already does.
        ensure!(
            phase.common.cancellation.is_none(),
            "generated_agent phase {:?} refuses cancellation: its planned-abort nodes merge \
             abort_after_ms with the policy deadline and keep the earlier, and a policy \
             cancellation settles a row exactly as the plan's own abort does, so the plan \
             would be credited with a cancellation it did not cause",
            phase.common.name
        );
        // The cache-pressure recycle rebuilds the phase from a cycling source
        // with immediate arrivals, which would silently drop the stream slots,
        // anchors, startup spacing, restart delays and the arrival schedule.
        ensure!(
            phase.common.agentic_cache_warmup_duration.is_none(),
            "generated_agent phase {:?} refuses agentic_cache_warmup_duration \
             (--agentic-cache-warmup-duration): the cache-pressure recycle replays trees with \
             immediate arrivals and cannot preserve the profile's stream or arrival pacing; \
             bound the warmup phase by its own request, session or duration count",
            phase.common.name
        );
        // A warmup phase is bounded by its own request, session or duration
        // count, and for this source nothing else
        // can bound it. The profile's stream duration never reaches a warmup
        // tree -- the lazy source writes no start deadline for one -- and the
        // fallback that bounds an otherwise unbounded warmup phase
        // (`bound_unbound_warmup_phases`) sizes itself off a non-excluded
        // phase's authored duration, which this source's profiling phase
        // deliberately does not author (its stop is the source's own plan).
        // With no stop of its own the phase never ends and the run never
        // reaches profiling. `warmup_requests_per_lane` is not a substitute:
        // it drives the cache-pressure lane-prime directive, which a lazily
        // planned source_paced phase does not build.
        ensure!(
            !is_warmup
                || phase.common.requests.is_some()
                || phase.common.sessions.is_some()
                || phase.common.duration.is_some(),
            "generated_agent warmup phase {:?} must declare its own stop: the profile's \
             stream duration never bounds a warmup tree, and the unbounded-warmup fallback \
             needs a profiling duration this source does not author, so without 'requests', \
             'sessions' or 'duration' the warmup never ends and the run never reaches \
             profiling (a duration-only profile is planned lazily and refuses 'requests'; \
             use 'sessions' or 'duration' there)",
            phase.common.name
        );
    }
    Ok(())
}

/// Whether a phase resolves to the `profiling` role.
///
/// Mirrors the oracle's `infer_legacy_phase_kind`: an
/// explicit kind wins; otherwise the canonical name `profiling` infers the
/// role. The name match is exact and case-sensitive (Python `in` on a str
/// set) — a case-variant name like `Profiling` with no kind stays kindless
/// and is not treated as profiling.
fn is_profiling(phase: &Phase) -> bool {
    matches!(
        infer_phase_role(&phase.common.name, phase.common.kind),
        Some(PhaseRole::Profiling)
    )
}

/// Reject duplicate phase names, case-insensitively.
fn validate_phase_names_unique(cfg: &BenchmarkConfig) -> Result<()> {
    let mut seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for phase in phases(cfg) {
        let key = phase.common.name.to_lowercase();
        if let Some(prev) = seen.get(&key) {
            bail!(
                "duplicate phase name '{}' conflicts with '{}' — names must be unique \
                 case-insensitively",
                phase.common.name,
                prev
            );
        }
        seen.insert(key, phase.common.name.clone());
    }
    Ok(())
}

/// The oracle's phase-name pattern (`BasePhaseConfig.name`,
/// `pattern=^[A-Za-z_][A-Za-z0-9_-]*$`). A field-level rule, so it fires ahead
/// of the after-validator group.
fn validate_phase_name_pattern(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let name = &phase.common.name;
        let mut chars = name.chars();
        let first_ok = chars
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == '_');
        let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        ensure!(
            first_ok && rest_ok,
            "Phase name '{name}' must match pattern '^[A-Za-z_][A-Za-z0-9_-]*$' \
             (letters, numbers, underscores, and hyphens; must start with a letter or underscore)"
        );
    }
    Ok(())
}

/// The oracle's Windows-reserved phase-name rule:
/// the basename before any dot, uppercased, must not be a Windows device name
/// — phase names become artifact path segments. It is the first rule inside
/// the oracle's `_validate_phase_constraints`, so it precedes the
/// reserved-name-kind check.
fn validate_windows_reserved_phase_names(cfg: &BenchmarkConfig) -> Result<()> {
    const WINDOWS_RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    for phase in phases(cfg) {
        let name = &phase.common.name;
        let basename = name.split('.').next().unwrap_or_default().to_uppercase();
        ensure!(
            !WINDOWS_RESERVED.contains(&basename.as_str()),
            "Phase name '{name}' is reserved by Windows and cannot be used as an \
             artifact directory name."
        );
    }
    Ok(())
}

/// Oracle `_validate_phase_constraints` (pinned
/// ai-dynamo/aiperf @ 62510dc2b): the canonical names `warmup`
/// and `profiling` are reserved for phases of that kind. The name match is
/// exact and case-sensitive (Python `in` on a str set), and the oracle checks
/// the post-inference kind — a canonical name with no authored kind infers
/// the reserved role, so only an explicit mismatching `kind` trips this. The
/// CLI's phase conversion rejects the mismatch at authoring; this is the
/// engine-layer backstop for wire producers that bypass it. It runs ahead of
/// the cross-phase profiling-required rule, matching the oracle's precedence
/// (phase-construction validators run before the config-level model
/// validators), so a standalone mismatched phase reports the reserved-name
/// error.
fn validate_reserved_phase_names(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let Some(reserved) = reserved_phase_role(&phase.common.name) else {
            continue;
        };
        let role = infer_phase_role(&phase.common.name, phase.common.kind);
        ensure!(
            role == Some(reserved),
            "Phase name '{}' is reserved for kind '{reserved}'; got kind '{}'.",
            phase.common.name,
            // A reserved name always resolves a role (inference maps it), so
            // the failure branch always prints the authored kind.
            role.map_or_else(|| "none".to_owned(), |role| role.to_string())
        );
    }
    Ok(())
}

/// Require at least one profiling-kind phase — warmup alone is not a benchmark.
fn validate_profiling_phase_required(cfg: &BenchmarkConfig) -> Result<()> {
    if !phases(cfg).iter().any(is_profiling) {
        bail!("a 'profiling' phase is required; got no profiling-kind phase");
    }
    Ok(())
}

/// Require each phase to declare a generic stop condition.
///
/// Every phase needs one of `requests`/`duration`/`sessions`, unless a named
/// `scenario` supplies the bound later. The requirement is gated on the phase
/// type: it applies to every phase EXCEPT `fixed_schedule`, whose replay
/// schedule is itself the stop condition — and a semantic warmup phase may
/// instead self-bound with the native-only `agentic_cache_warmup_duration`
/// cache-pressure deadline or `warmup_requests_per_lane` quota (no oracle
/// counterpart — both oracles read the fields off the profiling phase; the
/// runtime consumes them as warmup-phase bounds in `build_pressure_recycle`).
/// This mirrors the Python
/// `phase._stop_condition_required` ClassVar (`True` for every phase type
/// except `FixedSchedulePhase`), which is unrelated to whether the phase
/// carries an adaptive-scale controller. A resolved single graph-producing
/// dataset also intrinsically bounds its semantic warmup by finite corpus/
/// snapshot completion; this never exempts ordinary/agent warmup or profiling.
fn validate_phase_stops(cfg: &BenchmarkConfig) -> Result<()> {
    // A named scenario owns the benchmark invariants and auto-fills the phase
    // stop condition at resolution time, which runs after this pass.
    if cfg.scenario.is_some() {
        return Ok(());
    }
    let finite_graph = crate::config::model::workload_kind::workload_kind(cfg)
        == crate::config::model::workload_kind::WorkloadKind::Graph
        && cfg
            .datasets
            .as_ref()
            .is_some_and(|datasets| datasets.len() == 1)
        && !uses_trajectory_replay_engine(cfg)?;
    // A recorded-agent replay corpus is finite: the corpus itself bounds the
    // phase (the runtime caps a recorded-replay phase at its program count,
    // and a resume filter can only shrink that). Declaring a stop would
    // either truncate the corpus or recycle it, so none is required — an
    // intentional divergence from the oracle, which has no recorded-replay
    // phase kind.
    let recorded_replay_corpus = finite_graph
        && cfg
            .datasets
            .as_deref()
            .unwrap_or_default()
            .iter()
            .any(|dataset| match dataset {
                crate::config::model::dataset::Dataset::File(file) => {
                    file.format.as_deref() == Some("agent_recording")
                }
                _ => false,
            });
    // A finite-replay trajectory WEKA pass is bounded by the loaded corpus: each
    // selected root runs once and the phase drains, so no authored
    // requests/duration/sessions bound is required (and one would be refused
    // by the finite selector).
    let finite_replay = cfg.finite_replay == Some(true)
        && (finite_replay_format_pending(cfg) || selects_trajectory_engine(cfg)?);
    for phase in phases(cfg) {
        let c = &phase.common;
        // The oracle counts only requests/duration/sessions toward the stop
        // condition (the fork 754356e9a is identical), so for a NON-warmup role
        // `agentic_cache_warmup_duration` and `warmup_requests_per_lane` are
        // timing-layer metadata, never stops. A semantic warmup phase is exempt
        // (native-only surfaces, no oracle counterpart — both oracles read the
        // fields off the profiling phase): the native consumes them as
        // warmup-phase bounds (`build_pressure_recycle` in
        // `aiperf_workloads::graph::phase_runtime`), which self-bound the
        // phase. Semantic role includes kindless custom phases excluded from results.
        let warmup_self_bound = semantic_phase_role(&c.name, c.kind, c.exclude_from_results)
            == PhaseRole::Warmup
            && (c.agentic_cache_warmup_duration.is_some()
                || c.warmup_requests_per_lane.is_some()
                || finite_graph);
        // A `source_paced` phase carries no rate: the graph source's own finite
        // plan is its stop condition, exactly as for a recorded-replay corpus
        // above. The profile's `[load]` section sets the tree count and the
        // source ends on exhaustion, so a `requests` bound would truncate the
        // authored plan rather than bound the run; the equivalent Config-v2 journey authors no stop. Its
        // optional `concurrency` is a stream-count override, not a stop.
        let source_paced = matches!(phase.kind, PhaseKind::SourcePaced { .. });
        if !matches!(phase.kind, PhaseKind::FixedSchedule { .. })
            && !source_paced
            && c.requests.is_none()
            && c.duration.is_none()
            && c.sessions.is_none()
            && !warmup_self_bound
            && !recorded_replay_corpus
            && !finite_replay
        {
            bail!(
                "Phase '{}': at least one of 'requests', 'duration', or 'sessions' \
                 must be specified",
                c.name
            );
        }
    }
    Ok(())
}

fn validate_gamma_smoothness(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if let PhaseKind::Gamma {
            smoothness: Some(smoothness),
            ..
        } = phase.kind
        {
            ensure!(
                smoothness.is_finite() && smoothness > 0.0,
                "Phase '{}': smoothness must be finite and greater than 0",
                phase.common.name
            );
        }
    }
    Ok(())
}

fn validate_clustered_arrival_parameters(cfg: &BenchmarkConfig) -> Result<()> {
    use crate::config::model::phase::{
        validate_bartlett_lewis_parameters, validate_cox_parameters,
        validate_neyman_scott_parameters,
    };
    for phase in phases(cfg) {
        let result = match phase.kind {
            PhaseKind::NeymanScott {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => validate_neyman_scott_parameters(rate, cluster_size, cluster_span),
            PhaseKind::BartlettLewis {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => validate_bartlett_lewis_parameters(rate, cluster_size, cluster_span),
            PhaseKind::Cox {
                rate,
                intensity_shape,
                intensity_interval,
                ..
            } => validate_cox_parameters(rate, intensity_shape, intensity_interval),
            _ => Ok(()),
        };
        result.map_err(|error| anyhow!("Phase '{}': {error}", phase.common.name))?;
    }
    Ok(())
}

/// Required fields precede phase applicability and bounds in the oracle mixin.
/// Sustain duration is already a required, non-null resolved model field.
fn validate_adaptive_scale_required_fields(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if phase.common.adaptive_scale.is_some() && phase.common.duration.is_none() {
            bail!(
                "Phase '{}': adaptive_scale requires an explicit duration",
                phase.common.name
            );
        }
    }
    validate_adaptive_scale_sla_filters(cfg)
}

/// Mirror the oracle's strict range and effective-concurrency bounds after
/// required fields, phase applicability, and ramp inference have succeeded.
pub fn validate_adaptive_scale_bounds(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let Some(adaptive) = &phase.common.adaptive_scale else {
            continue;
        };
        // `serde_json::Number::as_f64` is total without `arbitrary_precision`,
        // so these `?`s are defensive: they describe representability, not a
        // finiteness check (JSON carries no NaN or infinity).
        let minimum = adaptive
            .minimum
            .as_f64()
            .context("adaptive control.min is not representable as f64")?;
        let maximum = adaptive
            .maximum
            .as_f64()
            .context("adaptive control.max is not representable as f64")?;
        ensure!(
            maximum > minimum,
            "Phase '{}': adaptive_scale control.max must be > control.min",
            phase.common.name
        );
        // Apply the oracle/distributed floors at static admission on every
        // route: integer actuators need a minimum of at least 1 and
        // `request_rate` needs a positive minimum.
        match adaptive.control_variable.as_str() {
            "concurrency" | "prefill_concurrency" | "users" => ensure!(
                minimum >= 1.0,
                "Phase '{}': adaptive {} minimum must be at least 1, got {minimum}",
                phase.common.name,
                adaptive.control_variable
            ),
            "request_rate" => ensure!(
                minimum > 0.0,
                "Phase '{}': adaptive request_rate minimum must be positive, got {minimum}",
                phase.common.name
            ),
            _ => {}
        }
        let Some(target) = phase_effective_concurrency(&phase.kind) else {
            continue;
        };
        validate_adaptive_bound(
            adaptive.control_variable.as_str(),
            minimum,
            maximum,
            Some(target),
        )
        .map_err(|why| anyhow::anyhow!("Phase '{}': {why}", phase.common.name))?;
    }
    Ok(())
}

/// The concurrency-dependent adaptive bound rule, shared by authored-config
/// validation and the lowered `PhaseSpec` check a load fork runs.
///
/// One implementation owns the rule, so for a document that authors
/// `control.max` a fork refuses where re-preparing the document would, and a
/// later change to the bound cannot make the two disagree. An inferred
/// `control.max` is not covered: the fork keeps the maximum inferred from the
/// original concurrency.
pub fn validate_adaptive_bound(
    control_variable: &str,
    minimum: f64,
    maximum: f64,
    concurrency: Option<u32>,
) -> Result<(), String> {
    let Some(target) = concurrency else {
        return Ok(());
    };
    if control_variable == "concurrency" && minimum > f64::from(target) {
        return Err(format!(
            "adaptive_scale control.min ({minimum}) must be <= concurrency ({target})"
        ));
    }
    if control_variable == "prefill_concurrency" && maximum > f64::from(target) {
        return Err(format!(
            "adaptive_scale prefill_concurrency control.max ({maximum}) must be <= \
             concurrency ({target})"
        ));
    }
    Ok(())
}

/// Effective session-concurrency target, mirroring the runtime's
/// `PhaseSpec::concurrency` (`crate::protocol::protocol_dto`).
///
/// The adaptive controller reads this effective target — including the optional
/// `user_centric` and `fixed_schedule` caps — so admission must use the same
/// answer, or it admits a `control.min`/`control.max` the controller cannot
/// honor. `source_paced` authors a stream-count override that
/// `PhaseSpec::concurrency` deliberately reports as `None`.
fn phase_effective_concurrency(kind: &PhaseKind) -> Option<u32> {
    match *kind {
        PhaseKind::Concurrency { concurrency } => Some(concurrency),
        PhaseKind::Poisson { concurrency, .. }
        | PhaseKind::NeymanScott { concurrency, .. }
        | PhaseKind::BartlettLewis { concurrency, .. }
        | PhaseKind::Cox { concurrency, .. }
        | PhaseKind::Gamma { concurrency, .. }
        | PhaseKind::Constant { concurrency, .. }
        | PhaseKind::UserCentric { concurrency, .. }
        | PhaseKind::FixedSchedule { concurrency, .. } => concurrency,
        // `agentic_replay` and `source_paced` carry no session-concurrency
        // target: the runtime's `PhaseSpec::concurrency` returns `None` for
        // both, and `agentic_replay` is a timing mode rather than a kind.
        PhaseKind::SourcePaced { .. } => None,
    }
}

/// Python `AdaptiveScalePhaseMixin._infer_*_control_max` refuses three families
/// of `adaptive_scale` combination that the phase shape already decides:
///
/// * a control variable the phase's own ramp already retargets — the
///   controller and the ramp would drive the same axis, so the oracle raises
///   `cannot be combined with <ramp>`;
/// * a control variable whose target the phase does not author — the oracle
///   raises `<variable> requires <target>`; and
/// * a control variable the phase's dispatch cannot carry — `request_rate`
///   needs a rate-controlled phase and `users` needs a `user_centric` phase.
///
/// The runtime enforces the same combinations in
/// `ramp_adaptive.rs::adaptive_runtime_extension` and `adaptive_run_config`,
/// but only after resolution, so without this the static surface blesses a
/// config that `profile` refuses at execution.
///
/// `concurrency` control on a `user_centric` phase is likewise deliberately
/// *not* refused: the local runtime accepts it (its slot pool is the session
/// pool), while the distributed issuer refuses every non-`users` control there
/// (`issuer_adaptive`). Admission cannot know the route, so this is a pinned
/// divergence (`adaptive_scale_concurrency_on_user_centric_is_admitted`).
///
/// `request_rate` on a `user_centric` phase is deliberately *not* refused:
/// the oracle accepts it (its `UserCentricPhase` inherits a rate-bearing
/// phase) while the native runtime excludes user-centric at
/// `ramp_adaptive.rs:274-282`. That native/oracle parity gap is deferred, so
/// the static surface must not pick a side.
fn validate_adaptive_scale_ramp_conflicts(cfg: &BenchmarkConfig) -> Result<()> {
    use crate::config::model::workload_kind::{WorkloadKind, workload_kind};

    let graph_workload = workload_kind(cfg) == WorkloadKind::Graph;
    for phase in phases(cfg) {
        let Some(adaptive) = &phase.common.adaptive_scale else {
            continue;
        };
        let name = &phase.common.name;
        match adaptive.control_variable.as_str() {
            "concurrency" => ensure!(
                phase.common.concurrency_ramp.is_none(),
                "Phase '{name}': adaptive_scale cannot be combined with \
                 concurrency_ramp; control.variable=concurrency already adjusts concurrency"
            ),
            "prefill_concurrency" => {
                ensure!(
                    !matches!(phase.kind, PhaseKind::UserCentric { .. }),
                    "Phase '{name}': adaptive prefill control is not exposed on \
                     user_centric phases"
                );
                ensure!(
                    phase.common.prefill_ramp.is_none(),
                    "Phase '{name}': adaptive_scale control.variable=prefill_concurrency \
                     cannot be combined with prefill_ramp"
                );
                ensure!(
                    phase_effective_concurrency(&phase.kind).is_some(),
                    "Phase '{name}': adaptive_scale prefill_concurrency requires concurrency"
                );
                // Scheduled execution builds its prefill pool only from an
                // authored cap, and the distributed scheduled issuer checks it
                // explicitly. Graph execution instead seeds an omitted cap from
                // the adaptive minimum; trajectory WEKA is refused by phase-type
                // validation before this route-specific rule.
                ensure!(
                    graph_workload || phase.common.prefill_concurrency.is_some(),
                    "Phase '{name}': adaptive_scale prefill_concurrency requires \
                     prefill_concurrency"
                );
            }
            "request_rate" => {
                ensure!(
                    matches!(
                        phase.kind,
                        PhaseKind::Poisson { .. }
                            | PhaseKind::NeymanScott { .. }
                            | PhaseKind::BartlettLewis { .. }
                            | PhaseKind::Cox { .. }
                            | PhaseKind::Gamma { .. }
                            | PhaseKind::Constant { .. }
                            | PhaseKind::UserCentric { .. }
                    ),
                    "Phase '{name}': adaptive_scale control.variable=request_rate requires \
                     a rate-controlled phase"
                );
                ensure!(
                    phase.common.rate_ramp.is_none(),
                    "Phase '{name}': adaptive_scale control.variable=request_rate cannot \
                     be combined with rate_ramp"
                );
                ensure!(
                    phase.common.rate_series.is_none(),
                    "Phase '{name}': adaptive_scale control.variable=request_rate cannot \
                     be combined with rate_series"
                );
            }
            "users" => ensure!(
                matches!(phase.kind, PhaseKind::UserCentric { .. }),
                "Phase '{name}': adaptive_scale control.variable=users requires a \
                 user_centric phase"
            ),
            _ => {}
        }
    }
    Ok(())
}

/// The adaptive controller is defined only for phases whose dispatch the
/// controller can retarget. The runtime refuses `fixed_schedule`,
/// `agentic_replay` and `source_paced` in
/// `ramp_adaptive.rs::adaptive_run_config`; the oracle refuses
/// `fixed_schedule` statically in `_validate_adaptive_scale_phase_type`.
///
/// The runtime also refuses the controller on any phase excluded from results
/// — a warmup phase — in `adaptive_run_config` (`adaptive_scale is supported
/// only on profiling phases`). A warmup phase never contributes to the SLA
/// window the controller steers on, so the controller would drive the run
/// toward a target no result reflects.
///
/// Trajectory WEKA lowers authored phases (and a synthesized warmup) to
/// `AgenticReplay` while retaining their adaptive controls, so that derived
/// route is refused as well. An authored `timing_mode: agentic_replay` alone
/// is not sufficient: `execution_input` strips it before the strict phase
/// factories, so an ordinary concurrency phase must remain admitted.
fn validate_adaptive_scale_phase_type(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if phase.common.adaptive_scale.is_none() {
            continue;
        }
        ensure!(
            !matches!(
                phase.kind,
                PhaseKind::FixedSchedule { .. } | PhaseKind::SourcePaced { .. }
            ),
            "Phase '{}': adaptive_scale is not defined for fixed_schedule or \
             source_paced phases",
            phase.common.name
        );
        ensure!(
            !selects_trajectory_engine(cfg)?,
            "Phase '{}': adaptive_scale is not supported by the trajectory replay engine (agentic_replay); \
             remove adaptive_scale or select --replay-engine graph",
            phase.common.name
        );
    }
    Ok(())
}

/// Apply the native result-scope refusal only after the ported kind/exclusion
/// consistency rule, so a contradictory authored kind keeps its own diagnostic.
fn validate_adaptive_scale_result_scope(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        ensure!(
            phase.common.adaptive_scale.is_none() || !phase.common.exclude_from_results,
            "Phase '{}': adaptive_scale is supported only on profiling phases",
            phase.common.name
        );
    }
    Ok(())
}

/// Python `_validate_adaptive_scale_required_fields` requires at least one SLA
/// filter whenever `adaptive_scale` is set; the native runtime refuses an empty
/// set in `validate_filters`
/// (`adaptive SLA filters are required`). Without a filter the controller has
/// no pass/fail signal, so it can never step and the phase would run to its
/// duration without converging.
fn validate_adaptive_scale_sla_filters(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let Some(adaptive) = &phase.common.adaptive_scale else {
            continue;
        };
        ensure!(
            !adaptive.sla_filters.is_empty(),
            "Phase '{}': adaptive_scale requires phase-level sla filters (author phases.sla)",
            phase.common.name
        );
        if let Err(error) = crate::model::metrics::sla_metric::validate_adaptive_sla_quality(
            adaptive
                .sla_filters
                .iter()
                .map(|filter| filter.metric_tag.as_str()),
        ) {
            bail!(
                "Phase '{}': adaptive_scale phase-level sla: {error}",
                phase.common.name
            );
        }
        for filter in &adaptive.sla_filters {
            if let Err(error) = crate::model::metrics::sla_metric::validate_adaptive_sla_filter(
                &filter.metric_tag,
                &filter.stat,
                &filter.op,
                filter.threshold,
            ) {
                bail!(
                    "Phase '{}': adaptive_scale phase-level sla: {error}",
                    phase.common.name
                );
            }
        }
    }
    Ok(())
}

/// Ensure seamless is not enabled on the first phase.
fn validate_seamless_not_on_first_phase(cfg: &BenchmarkConfig) -> Result<()> {
    if let Some(first) = phases(cfg).first()
        && first.common.seamless
    {
        bail!(
            "Phase config '{}' cannot have seamless=true because it is first; \
             seamless transitions only apply to subsequent phase configs",
            first.common.name
        );
    }
    Ok(())
}

/// Oracle `_validate_phase_constraints` (pinned
/// ai-dynamo/aiperf @ 62510dc2b): `exclude_from_results` must
/// agree with the phase's role — warmup is always excluded, profiling always
/// included. The oracle rejects only an *explicitly authored* mismatch and
/// silently coerces an unauthored value; the CLI's Config-v2 phase conversion
/// owns that authored half (`profile.rs`'s `into_phase`). The wire carries
/// only the resolved bool with no authored-vs-default provenance, so the
/// engine enforces the oracle's post-coercion invariant here: every native
/// producer emits the coerced value, and a foreign producer marking a
/// profiling phase excluded would hide the run's own numbers. A kindless
/// phase (a non-canonical name with no `kind`, which the oracle rejects but
/// native accepts) keeps its authored value.
fn validate_exclude_from_results_matches_kind(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let Some(role) = infer_phase_role(&phase.common.name, phase.common.kind) else {
            continue;
        };
        let required = matches!(role, PhaseRole::Warmup);
        ensure!(
            phase.common.exclude_from_results == required,
            "Phase '{}': exclude_from_results must be {required} for kind '{role}' \
             (warmup is always excluded; profiling is always included)",
            phase.common.name
        );
    }
    Ok(())
}

/// Refuse a kindless non-canonical phase that is not excluded from results.
///
/// The oracle rejects every such phase ("kind is required for non-canonical
/// phase names"). Native keeps one narrow extension -- a kindless phase
/// EXCLUDED from results is warmup, the shape distributed phase-base
/// accounting relies on -- but a kindless phase that is included would
/// silently execute AND be measured as profiling, without the scenario's
/// timing or profiling locks and under a name no reader recognizes as
/// profiling. That is refused with migration guidance instead.
fn validate_kindless_measured_phases(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if is_unrecognised_profiling_phase(
            &phase.common.name,
            phase.common.kind,
            phase.common.exclude_from_results,
        ) {
            bail!(
                "Phase '{}': kind is required for non-canonical phase names. A phase with no \
                 kind that is not excluded from results would silently run and be measured as \
                 profiling; set kind to 'profiling' (measured) or 'warmup', or set \
                 exclude_from_results: true to run it as warmup",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// oracle `_validate_phase_constraints`: a grace
/// period is a drain window on a duration-bounded phase, so it requires
/// `duration` to be set. The CLI's phase conversion rejects the combination
/// at authoring time; this is the engine-layer backstop for wire producers
/// that bypass it.
fn validate_grace_period_requires_duration(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if phase.common.grace_period.is_some() && phase.common.duration.is_none() {
            bail!(
                "Phase '{}': grace_period requires duration to be set",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// Prefill concurrency requires streaming to measure TTFT boundaries.
fn validate_prefill_requires_streaming(cfg: &BenchmarkConfig) -> Result<()> {
    let streaming = cfg.endpoint.as_ref().map(|e| e.streaming).unwrap_or(false);
    for phase in phases(cfg) {
        if phase.common.prefill_concurrency.is_some() && !streaming {
            bail!(
                "Phase '{}': prefill_concurrency requires endpoint.streaming=true",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// Prefill pressure cannot exceed a phase's explicit total concurrency cap.
fn validate_prefill_within_concurrency(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        let concurrency = match phase.kind {
            PhaseKind::Concurrency { concurrency } => Some(concurrency),
            PhaseKind::Poisson { concurrency, .. }
            | PhaseKind::NeymanScott { concurrency, .. }
            | PhaseKind::BartlettLewis { concurrency, .. }
            | PhaseKind::Cox { concurrency, .. }
            | PhaseKind::Gamma { concurrency, .. }
            | PhaseKind::Constant { concurrency, .. }
            | PhaseKind::UserCentric { concurrency, .. }
            | PhaseKind::FixedSchedule { concurrency, .. } => concurrency,
            // A `source_paced` concurrency counts root sessions, each of which
            // may fan out into many concurrent requests, so it bounds nothing
            // prefill pressure can be compared against.
            PhaseKind::SourcePaced { .. } => None,
        };
        if let (Some(prefill), Some(concurrency)) = (phase.common.prefill_concurrency, concurrency)
            && prefill > concurrency
        {
            bail!(
                "Phase '{}': prefill_concurrency ({prefill}) cannot exceed concurrency ({concurrency})",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// A `prefill_ramp` ramps the per-phase prefill admission pool, so it needs a
/// `prefill_concurrency` target to ramp. Every execution path fails closed on
/// an orphan ramp (`aiperf_engine::phase::execute::ramp_adaptive`,
/// `aiperf_workloads::graph::phase_runtime`, and the distributed
/// `credit_activation` issuer), but static validation only enforced it for
/// user-centric phases, so `config validate` blessed a rate / poisson / graph
/// phase that `profile` then refused at execution. Fixed-schedule phases refuse
/// the ramp itself, even with a target. Agent runs and user-centric phases
/// retain their earlier, dedicated diagnostics.
///
/// This rule must not key on `PhaseCommon::timing_mode`: execution projects the
/// authored phase into `PhaseSpec` with an exhaustive typed conversion that has
/// no timing-mode field (`aiperf_workloads::input::execution_input`), so it
/// selects no execution path and a phase carrying `timing_mode: agentic_replay`
/// keeps its authored kind — a targeted prefill ramp on it validates and runs.
/// Refusing it here would be a false refusal that `profile` does not share.
fn validate_prefill_ramp_requires_prefill_concurrency(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if phase.common.prefill_ramp.is_none()
            || matches!(phase.kind, PhaseKind::UserCentric { .. })
        {
            continue;
        }
        if matches!(phase.kind, PhaseKind::FixedSchedule { .. }) {
            bail!(
                "Phase '{}': fixed_schedule phases do not accept prefill_ramp; remove prefill_ramp",
                phase.common.name
            );
        }
        if phase.common.prefill_concurrency.is_none() {
            bail!(
                "Phase '{}': prefill_ramp requires prefill_concurrency",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// File formats whose loaders always produce timing the generic first-record
/// probe cannot see: the oracle's exact `_implicit_timing_types`. All five are
/// ported: `baseten_trace` is a scheduled-path format whose composer stamps
/// `timestamp_ms`/`delay_ms`
/// on every turn (`aiperf_workloads::dataset::baseten`) and is Parquet,
/// which the JSONL probe cannot read; `tracelab` nests timing under
/// `timing_events[]` and routes to the graph workload natively, where passing
/// the gate by type matches the oracle and leaves downstream behavior
/// unchanged; `weka_trace` nests timing under `requests[].t` behind a
/// `{id, models, block_size, hash_id_scope, requests}` object and is usually a
/// directory, so neither the JSONL nor the directory probe sees it. Excluding
/// any of them would falsely reject fixed-schedule runs the oracle accepts by
/// type.
pub const IMPLICIT_TIMING_FORMATS: [&str; 5] = [
    "sagemaker_data_capture",
    "burst_gpt_trace",
    "baseten_trace",
    "tracelab",
    "weka_trace",
];

/// The timing entry the oracle's `DatasetResolver` would record for the run's
/// dataset.
enum DatasetTiming {
    /// No entry: synthetic, absent, or unverifiable
    /// (the oracle raises its "could not verify" message when the map has no
    /// key for the dataset).
    Unverifiable,
    /// A resolved entry; the bool is the oracle's map value.
    Known(bool),
    /// A path-backed file in a probe-able format: the oracle probes the file
    /// during resolution; natively the CLI plan-time probe owns filesystem
    /// reads (`canonical_plan::validate_fixed_schedule_timing_files`).
    Deferred,
}

/// Resolve the timing entry for the run's first dataset, mirroring the
/// oracle: public datasets read catalog metadata (the
/// oracle's `PublicDatasetLoaderMetadata.has_timing_data`); inline records
/// probe the first record's `timestamp`/`delay`;
/// implicit-timing formats are accepted by type. Path-backed files defer to
/// the CLI plan-time probe, including `dag_jsonl`, whose timing lives on its
/// first turn rather than at the conversation root.
fn dataset_timing_entry(cfg: &BenchmarkConfig) -> Result<DatasetTiming> {
    let dataset = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first());
    Ok(match dataset {
        None | Some(Dataset::Synthetic(_)) => DatasetTiming::Unverifiable,
        // Agent task instructions carry no timing data to verify.
        Some(Dataset::AgentTasks(_)) => DatasetTiming::Unverifiable,
        Some(Dataset::Public(public)) => match public_catalog::lookup(&public.name) {
            // A public DAG's catalog entry does not assert timing for every
            // subset. An explicit fixed schedule defers to runtime admission
            // over the lowered graph input instead of refusing before resolution.
            Some(meta) if meta.format == "dag_jsonl" => DatasetTiming::Deferred,
            Some(meta) => DatasetTiming::Known(meta.has_timing),
            // An uncatalogued name cannot verify timing data; the oracle fails
            // its plugin metadata lookup at the same resolution stage.
            None => DatasetTiming::Unverifiable,
        },
        Some(Dataset::File(file)) => {
            if let Some(records) = file
                .records_value()
                .context("dataset.records must decode within the JSON number domain")?
            {
                DatasetTiming::Known(first_record_has_timing(&records, file.format.as_deref()))
            } else if file
                .format
                .as_deref()
                .is_some_and(|format| IMPLICIT_TIMING_FORMATS.contains(&format))
            {
                DatasetTiming::Known(true)
            } else if file.path.is_some() {
                DatasetTiming::Deferred
            } else {
                DatasetTiming::Unverifiable
            }
        }
    })
}

/// First-record `timestamp`/`delay` presence over inline records, matching
/// the oracle: a pools map probes the first pool's first record
/// (serde_json `preserve_order` keeps insertion order,
/// matching the oracle's dict iteration), and a non-object record carries no
/// timing. The oracle accepts any non-null value.
fn first_record_has_timing(records: &serde_json::Value, format: Option<&str>) -> bool {
    let first = match records {
        serde_json::Value::Array(items) => items.first(),
        serde_json::Value::Object(pools) => pools
            .values()
            .next()
            .and_then(serde_json::Value::as_array)
            .and_then(|pool| pool.first()),
        _ => None,
    };
    first.is_some_and(|record| record_has_timing(record, format))
}

/// Probe timing presence without replacing loader validation of timing values.
///
/// Multi-turn and DAG loaders own timing on their first nested turn. Other
/// formats retain the root-only probe; an unauthored format may use the same
/// structural shape. A `dag_jsonl` fixed schedule replays recorded timestamps
/// only — its executor treats a predecessor gap as a dependency and would drop
/// a delay — so its probe reads the first turn's `timestamp` alone. A
/// request-free orchestrator defers to the lowered graph, whose child turns
/// own the timing evidence; the conversation DTO forbids root-level timing.
pub fn record_has_timing(record: &serde_json::Value, format: Option<&str>) -> bool {
    if format == Some("dag_jsonl") {
        return record
            .get("orchestrator")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
            || record
                .get("turns")
                .and_then(serde_json::Value::as_array)
                .and_then(|turns| turns.first())
                .is_some_and(|turn| {
                    turn.get("timestamp")
                        .is_some_and(|timestamp| !timestamp.is_null())
                });
    }
    let has_timing = |value: &serde_json::Value| {
        ["timestamp", "delay"]
            .iter()
            .any(|key| value.get(*key).is_some_and(|value| !value.is_null()))
    };
    has_timing(record)
        || (format.is_none_or(|format| format == "multi_turn")
            && record
                .get("turns")
                .and_then(serde_json::Value::as_array)
                .and_then(|turns| turns.first())
                .is_some_and(has_timing))
}

/// Oracle port: a `fixed_schedule` phase requires timing data verified at
/// config resolution (`TimingResolver._validate_fixed_schedule_timing`),
/// not discovered post-load.
/// Messages match the oracle exactly, with the native single-dataset label
/// `default`. A path-backed file in a non-implicit format defers to the CLI
/// plan-time probe; the engine's post-load rejection stays as defense in depth.
fn validate_fixed_schedule_timing_data(cfg: &BenchmarkConfig) -> Result<()> {
    let Some((index, phase)) = phases(cfg)
        .iter()
        .enumerate()
        .find(|(_, phase)| matches!(phase.kind, PhaseKind::FixedSchedule { .. }))
    else {
        return Ok(());
    };
    let has_entry = match dataset_timing_entry(cfg)? {
        DatasetTiming::Deferred | DatasetTiming::Known(true) => return Ok(()),
        DatasetTiming::Unverifiable => false,
        DatasetTiming::Known(false) => true,
    };
    let dag_jsonl = matches!(
        cfg.datasets.as_deref().and_then(|datasets| datasets.first()),
        Some(Dataset::File(file)) if file.format.as_deref() == Some("dag_jsonl")
    );
    Err(DatasetTimingValidationError {
        index,
        phase_name: phase.common.name.clone(),
        has_entry,
        dag_jsonl,
        authored_phase_list: None,
    }
    .into())
}

/// The first-record timing refusal for a `fixed_schedule` phase.
///
/// Other formats keep the oracle's message. A `dag_jsonl` fixed schedule
/// replays recorded turn `timestamp`s only (a `delay` is not replayed), so its
/// refusal names that field alone instead of offering `delay`; the oracle
/// refuses every `dag_jsonl` fixed schedule at its root-only probe, so there is
/// no oracle wording to keep. Static validation and both plan-time probes share
/// this text.
pub fn fixed_schedule_missing_timing_message(phase_name: &str, format: Option<&str>) -> String {
    if format == Some("dag_jsonl") {
        format!(
            "Phase '{phase_name}' uses fixed_schedule, which replays a dag_jsonl dataset at \
             its recorded turn timestamps, but dataset 'default' has no timing data in its \
             first record: add a `timestamp` to the first turn of every root conversation (a \
             `delay` is not replayed)"
        )
    } else {
        format!(
            "Phase '{phase_name}' uses fixed_schedule which requires timestamp or delay fields \
             in the dataset, but dataset 'default' has no timing data in its first record"
        )
    }
}

/// Closed timing-admission cause with a local-only authored phase label.
/// Public diagnostics use only the generated index and static guidance.
#[derive(Clone)]
pub struct DatasetTimingValidationError {
    index: usize,
    phase_name: String,
    has_entry: bool,
    dag_jsonl: bool,
    authored_phase_list: Option<bool>,
}

impl DatasetTimingValidationError {
    /// Bind source-only map/list shape without changing execution policy.
    pub fn with_authored_phase_list(mut self, is_list: Option<bool>) -> Self {
        self.authored_phase_list = is_list;
        self
    }

    /// Exact authoring location when shape is known, normalized otherwise.
    pub fn authoring_path(&self) -> String {
        if self.authored_phase_list == Some(false) {
            "benchmark.phases.type".to_owned()
        } else {
            format!("benchmark.phases[{}].type", self.index)
        }
    }

    /// Accepted consumption policies when this dataset cannot prove timing.
    pub fn guidance(&self) -> &'static str {
        "fixed_schedule requires verified dataset timing; this dataset does not establish it. Use type: concurrency for non-replay consumption, or select a timing-enabled dataset such as exgentic or exgentic_v2 for fixed_schedule"
    }

    /// Keep the closed cause when credentials require its local label scrubbed.
    pub fn scrub_phase_name(&self, scrub: impl FnOnce(&str) -> String) -> Self {
        let mut result = self.clone();
        result.phase_name = scrub(&self.phase_name);
        result
    }
}

impl std::fmt::Display for DatasetTimingValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.has_entry {
            formatter.write_str(&fixed_schedule_missing_timing_message(
                &self.phase_name,
                self.dag_jsonl.then_some("dag_jsonl"),
            ))
        } else {
            write!(
                formatter,
                "Phase '{}' uses fixed_schedule, but could not verify timing data for dataset 'default'",
                self.phase_name
            )
        }
    }
}

impl std::fmt::Debug for DatasetTimingValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DatasetTimingValidationError")
            .field("index", &self.index)
            .field("has_entry", &self.has_entry)
            .finish_non_exhaustive()
    }
}

impl std::error::Error for DatasetTimingValidationError {}

/// Fields that act on profiling results must never be stamped on warmup.
fn validate_profiling_only_fields(cfg: &BenchmarkConfig) -> Result<()> {
    for phase in phases(cfg) {
        if let Some(threshold) = phase.common.failed_request_threshold {
            ensure!(
                threshold.is_finite() && (0.0..=1.0).contains(&threshold),
                "Phase '{}': failed_request_threshold must be finite and in [0.0, 1.0]",
                phase.common.name
            );
        }
        if !is_profiling(phase) && phase.common.failed_request_threshold.is_some() {
            bail!(
                "Phase '{}': failed_request_threshold is profiling-only",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// Keep named endpoint-profile references structural: keys must be non-empty,
/// carry no surrounding whitespace, and never redefine reserved `default`.
fn validate_endpoint_profile_names(cfg: &BenchmarkConfig) -> Result<()> {
    for profile_id in cfg.endpoint_profiles.keys() {
        if profile_id.trim().is_empty() || profile_id != profile_id.trim() {
            bail!("endpoint_profiles keys must be non-empty and contain no surrounding whitespace");
        }
        if profile_id == "default" {
            bail!(
                "endpoint_profiles cannot redefine reserved profile 'default'; \
                 use benchmark.endpoint for that profile"
            );
        }
    }
    Ok(())
}

/// Validate control-hook transport admission and the actual HTTP(S) origins.
///
/// HTTP and gRPC inference admit hooks, but a gRPC inference URL is never
/// reinterpreted as HTTP. A separate `server_profiler.urls` list supplies the
/// HTTP(S) control plane for gRPC profiling; reset always uses inference origins.
/// Shared config validation calls this after the profiling-phase prerequisite;
/// distributed admission also calls it before preparing controller-owned hooks.
pub fn validate_control_hook_transport(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    if endpoint.reset_kv_cache.is_none() && endpoint.server_profiler.is_none() {
        return Ok(());
    }
    if let Some(transport) = cfg.transport.as_ref() {
        ensure!(
            matches!(transport, Transport::Http | Transport::Grpc),
            "endpoint.reset_kv_cache and endpoint.server_profiler require HTTP or gRPC transport; \
             unsupported transport '{}'",
            transport.canonical_id()
        );
    }
    let has_http_inference_origins = || {
        !endpoint.urls.is_empty()
            && endpoint.urls.iter().all(|raw| {
                url::Url::parse(raw).is_ok_and(|url| {
                    matches!(url.scheme(), "http" | "https") && url.host().is_some()
                })
            })
    };
    if endpoint.reset_kv_cache.is_some() {
        ensure!(
            has_http_inference_origins(),
            "endpoint.reset_kv_cache requires http:// or https:// control origins in endpoint.urls"
        );
    }
    if let Some(profiler) = &endpoint.server_profiler {
        if let Some(urls) = &profiler.urls {
            super::model::endpoint::validate_server_profiler_urls(urls)?;
        } else {
            ensure!(
                has_http_inference_origins(),
                "endpoint.server_profiler requires http:// or https:// control origins in \
                 endpoint.urls; configure endpoint.server_profiler.urls for a separate HTTP(S) profiler"
            );
        }
    }
    Ok(())
}

/// Gate explicit AWS SigV4 signing intent (fail closed).
///
/// The `aws_*` fields are SigV4 signing parameters: they have no effect unless
/// `endpoint.auth_type` is `"sigv4"`. The Rust port resolves no botocore
/// service model, so SigV4 intent requires a non-empty region, plus a
/// non-empty signing name unless the SageMaker transport supplies it (the
/// `sagemaker-runtime` API signs as `sagemaker`). Any legal signing name is
/// accepted, matching the oracle's `_validate_sigv4_auth` (ai-dynamo/aiperf
/// @ 0787354a), which only requires the value to be non-empty: the name is the
/// credential scope, so `execute-api`, `sagemaker`, `bedrock` and every other
/// AWS signing name the operator targets are valid. The signer rejects a
/// component that is not a legal credential-scope token, so that character rule
/// is applied here too. A name that contradicts the transport's derived scope
/// (anything but `sagemaker` on the SageMaker transport) is refused here rather
/// than producing a signature mismatch on every request. Signing is an
/// HTTP-family transport feature, so a non-signing transport selection rejects
/// it. The endpoint-local rules
/// (cleartext remotes, multipart bodies, reserved headers) live in the
/// engine-side endpoint validation, which also covers named profiles and
/// control-hook profiles that never pass through here.
/// Whether `service` is a legal AWS SigV4 credential-scope component.
///
/// The signer (`SigV4Request::explicit`) accepts only lowercase ASCII letters,
/// digits, and `-`. Checking the same rule at config time turns a late engine
/// binding failure — which Kubernetes admission cannot see — into a config
/// error, and rejects values like `"Bedrock"`, `" bedrock"`, and
/// `"bedrock/x"` that would otherwise pass every pre-dispatch check.
pub fn is_valid_sigv4_service(service: &str) -> bool {
    !service.is_empty()
        && service
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// The read-idle deadline is enforced by the HTTP wire client only.
///
/// `endpoint.readIdleTimeout` is a native addition to the HTTP transport: the
/// head wait and the body read both re-arm a timer on wire progress
/// (`crate::transport_http_wire`). The gRPC client carries only the
/// whole-request `total_timeout_ns` and has no per-message idle timer, so a
/// gRPC run configured with a read-idle bound would stay silent until its
/// total deadline — a flag accepted and silently ignored, which is worse than
/// one refused.
///
/// WebSocket has a separate live-stream timeout. Resolved runs carry no
/// read-idle authorship, so this gate rejects non-default values; the canonical
/// materializer also rejects explicitly authored defaults before provenance is
/// lost. An implicit default remains inert on both non-HTTP transports.
fn validate_read_idle_transport(cfg: &BenchmarkConfig) -> Result<()> {
    let (transport, alternative) = match cfg.transport.as_ref() {
        Some(Transport::Grpc) => ("gRPC", "use the whole-request endpoint.timeout instead"),
        Some(Transport::Websocket(_)) => (
            "WebSocket",
            "use benchmark.transport.stream_idle_timeout_seconds instead",
        ),
        _ => return Ok(()),
    };
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    ensure!(
        endpoint.read_idle_timeout == super::model::endpoint::default_read_idle_timeout(),
        "endpoint.readIdleTimeout (--read-idle-timeout-seconds) applies to HTTP transports; \
         this run uses {transport}. Remove the option and {alternative}, or \
         switch to an HTTP endpoint to keep the read-idle bound."
    );
    Ok(())
}

fn validate_sigv4_auth(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    let auth_type = endpoint.auth_type;
    if auth_type != Some(EndpointAuthType::Sigv4) {
        let mut unused = Vec::new();
        if endpoint.aws_region.is_some() {
            unused.push("aws_region");
        }
        if endpoint.aws_profile.is_some() {
            unused.push("aws_profile");
        }
        if endpoint.aws_service.is_some() {
            unused.push("aws_service");
        }
        ensure!(
            unused.is_empty(),
            "endpoint.{fields} {verb} no effect unless endpoint.auth_type is \"sigv4\"",
            fields = unused.join(", "),
            verb = if unused.len() == 1 { "has" } else { "have" },
        );
        return Ok(());
    }
    let transport_is_sagemaker = cfg.transport.as_ref().is_some_and(Transport::is_sagemaker);
    ensure!(
        endpoint
            .aws_region
            .as_deref()
            .is_some_and(|region| !region.trim().is_empty()),
        "endpoint.aws_region is required when endpoint.auth_type is \"sigv4\""
    );
    // The SageMaker transport derives the signing scope from the transport
    // (the `sagemaker-runtime` API signs as `sagemaker`), so an authored
    // `aws_service` is optional there; every other transport still requires
    // it. An authored value is used verbatim as the credential scope, so any
    // non-empty signing name is accepted (the oracle only rejects a missing
    // one) — but it must still be a name the signer will accept, and it must
    // not contradict a transport that derives its own scope.
    ensure!(
        transport_is_sagemaker
            || endpoint
                .aws_service
                .as_deref()
                .is_some_and(|service| !service.trim().is_empty()),
        "endpoint.aws_service is required when endpoint.auth_type is \"sigv4\""
    );
    if let Some(service) = endpoint
        .aws_service
        .as_deref()
        .filter(|service| !service.trim().is_empty())
    {
        ensure!(
            is_valid_sigv4_service(service),
            "endpoint.aws_service {service:?} is not a valid AWS signing name; it must contain \
             only lowercase ASCII letters, digits, and '-'"
        );
        ensure!(
            !transport_is_sagemaker || service == "sagemaker",
            "endpoint.aws_service {service:?} conflicts with the sagemaker transport, which \
             signs its requests in the \"sagemaker\" scope; omit aws_service or set it to \
             \"sagemaker\""
        );
    }
    if let Some(transport) = cfg.transport.as_ref() {
        ensure!(
            matches!(transport, Transport::Http | Transport::SageMaker),
            "endpoint.auth_type \"sigv4\" requires a transport that signs requests \
             (\"http\" or \"sagemaker\"); transport type \"{}\" does not sign requests",
            transport.canonical_id(),
        );
    }
    // The api-key pairing warning lives in `warn_api_key_ignored_with_signing`,
    // which the parent CLI calls once per process: `validate()` runs several
    // times per run (per-trial prepare, parent static validation, then the
    // engine child revalidates the wire request), while the oracle emits the
    // warning exactly once per invocation.
    Ok(())
}

/// Warn that an authored API key is dropped when request signing is on.
///
/// A warning, not an error: rejecting the pair would stop anyone who keeps a
/// key in a shared config from enabling signing (oracle
/// `_validate_sigv4_auth`, ai-dynamo/aiperf
/// 0787354a). The endpoints drop the key whenever `auth_type` is set, so it
/// never reaches the wire. The serialized redaction placeholder is skipped:
/// flows that validate a redacted copy would otherwise warn about a key that
/// is not even present.
///
/// Deliberately not part of [`validate`] — see the pointer at the end of
/// `validate_sigv4_auth`. The oracle prints this exactly once per invocation;
/// the parent CLI emits it once per process through this function.
pub fn warn_api_key_ignored_with_signing(cfg: &BenchmarkConfig) {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return;
    };
    if endpoint.auth_type != Some(EndpointAuthType::Sigv4) {
        return;
    }
    if let Some(api_key) = endpoint.api_key.as_deref()
        && !api_key.is_empty()
        && api_key != crate::model::exchange::redact::REDACTED_VALUE
    {
        tracing::warn!(
            // Static text this module authored: it carries no peer or authored
            // value, so the console sink's credential pass must not run over it.
            // Applied anyway, `api-key` reads as a field name and the pass eats
            // the word after it -- "is ignored" became "<redacted> ignored" and
            // "API-key auth" became "API-key <redacted>", leaving a warning an
            // operator cannot recognise or grep for.
            already_redacted = true,
            "--api-key is ignored when --auth-type {} is set: request signing replaces \
             API-key auth, so the key is not sent. Drop --api-key to silence this warning.",
            EndpointAuthType::Sigv4.as_str(),
        );
    }
}

/// Whether explicit-empty retention cannot reach the canonical Chat stream parser.
pub fn allow_empty_content_is_inactive(
    cfg: &BenchmarkConfig,
    canonical_endpoint_type: &str,
) -> bool {
    cfg.endpoint.as_ref().is_some_and(|endpoint| {
        endpoint.allow_empty_content && (!endpoint.streaming || canonical_endpoint_type != "chat")
    })
}

/// Warn when the explicit-empty streaming option cannot reach the Chat parser.
///
/// This is deliberately outside [`validate`]: the parent CLI calls it once per
/// process after successful validation, while the engine repeats validation
/// without emitting user-facing warnings. The text matches upstream a4627193,
/// including Python's boolean spelling.
pub fn warn_inactive_allow_empty_content(cfg: &BenchmarkConfig, canonical_endpoint_type: &str) {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return;
    };
    if allow_empty_content_is_inactive(cfg, canonical_endpoint_type) {
        tracing::warn!(
            already_redacted = true,
            "--allow-empty-content has no effect unless --streaming is set with endpoint type \
             'chat' (got streaming={}, type '{}'). Drop --allow-empty-content to silence this warning.",
            if endpoint.streaming { "True" } else { "False" },
            canonical_endpoint_type,
        );
    }
}

/// Reject a verbatim system prompt that conflicts with synthetic context shape.
///
/// Whether the selected endpoint can carry a system message is registry-owned
/// capability metadata and is validated after the endpoint registry is frozen.
fn validate_system_prompt_compatibility(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(dataset) = cfg.datasets.as_ref().and_then(|datasets| datasets.first()) else {
        return Ok(());
    };
    let system_prompt = match dataset {
        Dataset::Synthetic(dataset) => dataset.system_prompt.as_deref(),
        Dataset::File(dataset) => dataset.system_prompt.as_deref(),
        Dataset::Public(dataset) => dataset.system_prompt.as_deref(),
        // Agent tasks carry instructions, not a system-prompt field.
        Dataset::AgentTasks(_) => None,
    };
    let Some(system_prompt) = system_prompt else {
        return Ok(());
    };
    if system_prompt.trim().is_empty() {
        bail!("system prompt cannot be empty or whitespace-only");
    }

    if let Dataset::Synthetic(dataset) = dataset
        && let Some(prefixes) = dataset.prefix_prompts.as_ref()
    {
        if prefixes.shared_system_length.is_some() {
            bail!(
                "--system-prompt/--system-prompt-file and \
                 --shared-system-prompt-length are mutually exclusive: both fill \
                 the system message"
            );
        }
        if prefixes.pool_size.is_some_and(|value| value > 0)
            || prefixes.length.is_some_and(|value| value > 0)
        {
            bail!(
                "--system-prompt/--system-prompt-file and \
                 --num-prefix-prompts/--prefix-prompt-length are mutually exclusive: \
                 both fill the system-message prefix slot"
            );
        }
    }

    Ok(())
}

/// A synthetic warmup-isolation system marker requires a statically present
/// system message; a verbatim prompt satisfies that contract.
fn validate_warmup_isolation_system(cfg: &BenchmarkConfig) -> Result<()> {
    if cache_bust_target(cfg) != CacheBustTarget::WarmupIsolationSystem {
        return Ok(());
    }
    let Some(Dataset::Synthetic(dataset)) =
        cfg.datasets.as_ref().and_then(|datasets| datasets.first())
    else {
        return Ok(());
    };
    let has_system = dataset.system_prompt.is_some()
        || dataset
            .prefix_prompts
            .as_ref()
            .is_some_and(|prefixes| prefixes.shared_system_length.is_some());
    if !has_system {
        bail!(
            "cache_bust=warmup_isolation_system requires a shared system prompt, \
             but no shared_system_length or verbatim system prompt is configured \
             on the synthetic dataset. The marker would silently fall through to \
             the user turn, making it indistinguishable from \
             warmup_isolation_first_turn. Either set \
             prefix_prompts.shared_system_length (--shared-system-prompt-length), \
             pass --system-prompt/--system-prompt-file, or switch to \
             cache_bust=warmup_isolation_first_turn"
        );
    }
    Ok(())
}

/// Warmup-isolation cache-bust marker injection mutates the first-user-turn
/// prompt structure in place. Agentic-replay workloads replay that same
/// structure across turns, so the mutation corrupts later turns. Python
/// rejects the combination at config time; Rust must
/// do the same.
///
/// NOTE (ported-partial): Python resolves a scenario's declared `timing_mode`
/// through the scenario registry (`get_scenario(...).timing_mode`) and rejects
/// the cache-bust when that lock is agentic_replay. A scenario like
/// `inferencex-agentx-mvp` locks `timing_mode = agentic_replay`, but does so
/// without stamping an explicit per-phase `timing_mode`, so
/// `profiling_is_agentic_replay` alone cannot see it. That
/// resolution is a runtime-only registry lookup with no representation in the
/// typed config, so the scenario branch is DEFERRED here: when a `scenario` is
/// set we return `Ok`, leaving the scenario-lock check to the runtime scenario
/// resolver. The no-scenario branch (the fully config-time-checkable case) is
/// ported exactly.
pub fn validate_warmup_isolation_not_agentic_replay(cfg: &BenchmarkConfig) -> Result<()> {
    let is_warmup_isolation = matches!(
        cache_bust_target(cfg),
        CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
    );
    if !is_warmup_isolation {
        return Ok(());
    }
    // Scenario-locked timing_mode is resolved from the scenario registry at
    // runtime, not at config time; defer that branch to the runtime resolver.
    if cfg.scenario.is_some() {
        return Ok(());
    }
    // Explicit agentic_replay timing mode in profiling phases is incompatible
    // with warmup-isolation cache-bust, as the marker mutation persists across
    // the warmup→profiling boundary in agentic-replay sessions.
    if profiling_is_agentic_replay(cfg) {
        bail!(
            "warmup-isolation cache-bust is incompatible with the {AGENTIC_REPLAY} workload: \
             marker injection mutates the shared prompt structure agentic replay depends on. \
             Use cache_bust=none for agentic_replay workloads or one of the RID-based targets \
             (system_prefix, first_turn_prefix, etc.) for per-trajectory isolation"
        );
    }
    Ok(())
}

/// The agentic-replay timing-mode identifier (Python `TimingMode.AGENTIC_REPLAY`).
const AGENTIC_REPLAY: &str = "agentic_replay";

/// Refuse `end_conversation_on_truncation` where no linear conversation chain
/// exists to end.
///
/// Mirrors the oracle's startup rejection: a DAG (graph) dataset's branch
/// lifecycle belongs to the branch orchestrator, and agentic replay owns its
/// own session recycling, so neither may silently accept an option that would
/// never fire.
fn validate_end_conversation_on_truncation(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        if !crate::config::model::dataset::end_conversation_on_truncation_enabled(dataset) {
            continue;
        }
        let is_agentic_replay = profiling_is_agentic_replay(cfg)
            || matches!(
                cfg.scenario.as_deref(),
                Some("agentx" | "inferencex-agentx-mvp")
            );
        ensure!(
            !is_agentic_replay && !crate::config::model::workload_kind::is_graph_dataset(dataset),
            "end_conversation_on_truncation (--end-conversation-on-truncation) is not supported \
             for DAG datasets or agentic replay; pass --no-end-conversation-on-truncation."
        );
    }
    Ok(())
}

/// Resolve the default dataset's selected cache-bust block.
///
/// Mirrors Python `_get_cache_bust_config`: the synthetic `prompts` block wins;
/// file-backed and public datasets use their dataset-level block. An absent
/// dataset or block selects no cache-busting.
fn dataset_cache_bust(dataset: &Dataset) -> Option<super::model::dataset::CacheBust> {
    match dataset {
        Dataset::Synthetic(dataset) => dataset.prompts.cache_bust,
        Dataset::File(dataset) => dataset.cache_bust,
        Dataset::Public(dataset) => dataset.cache_bust,
        Dataset::AgentTasks(_) => None,
    }
}

fn selected_cache_bust(cfg: &BenchmarkConfig) -> Option<super::model::dataset::CacheBust> {
    cfg.datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
        .and_then(dataset_cache_bust)
}

fn cache_bust_target(cfg: &BenchmarkConfig) -> CacheBustTarget {
    selected_cache_bust(cfg)
        .map(|cache_bust| cache_bust.target)
        .unwrap_or(CacheBustTarget::None)
}

/// Resolve one dataset's effective target, including its recorded synthesis
/// override, for media UUID validation.
fn effective_cache_bust_media_target(
    dataset: &Dataset,
    selected: CacheBustTarget,
) -> Result<CacheBustTarget> {
    let synthesis = match dataset {
        Dataset::File(dataset) => dataset.synthesis.as_ref(),
        Dataset::Public(dataset) => dataset.synthesis.as_ref(),
        Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
    };
    let Some(target) = synthesis.and_then(|synthesis| synthesis.get("cache_bust_target")) else {
        return Ok(selected);
    };
    serde_json::from_value(target.clone())
        .map_err(|error| anyhow::anyhow!("dataset.synthesis.cache_bust_target is invalid: {error}"))
}

/// Media UUID suffixing extends a RID target and is specific to Chat's UUID
/// emission, matching the oracle's child- then parent-validation order.
fn validate_cache_bust_media_uuids(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_ref().into_iter().flatten() {
        let Some(cache_bust) =
            dataset_cache_bust(dataset).filter(|cache_bust| cache_bust.media_uuids)
        else {
            continue;
        };
        let target = effective_cache_bust_media_target(dataset, cache_bust.target)?;
        ensure!(
            matches!(
                target,
                CacheBustTarget::SystemPrefix
                    | CacheBustTarget::SystemSuffix
                    | CacheBustTarget::FirstTurnPrefix
                    | CacheBustTarget::FirstTurnSuffix
            ),
            "--cache-bust-media-uuids requires a RID --cache-bust target \
             (system_prefix, system_suffix, first_turn_prefix, first_turn_suffix), got {}",
            target.as_snake_str()
        );
    }
    if !selected_cache_bust(cfg).is_some_and(|cache_bust| cache_bust.media_uuids) {
        return Ok(());
    }
    let endpoint_type = cfg
        .endpoint
        .as_ref()
        .map(|endpoint| endpoint.endpoint_type.0.as_str())
        .unwrap_or("none");
    ensure!(
        endpoint_type == "chat",
        "--cache-bust-media-uuids requires endpoint type 'chat', got '{endpoint_type}'"
    );
    Ok(())
}

/// The profiling-kind phases, in authored order.
fn profiling_phases(cfg: &BenchmarkConfig) -> impl Iterator<Item = &Phase> {
    phases(cfg).iter().filter(|p| is_profiling(p))
}

/// Validate recorded-agent graph authoring before worker construction.
fn validate_recorded_agent_replay(cfg: &BenchmarkConfig) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        let Some(graph) = file.graph.as_ref() else {
            continue;
        };
        if file.format.as_deref() != Some("agent_recording") {
            bail!("dataset.graph is only supported with dataset.format=agent_recording");
        }
        if graph.eval_run.is_some() && graph.source_format != RecordedAgentSourceFormat::EvalRun {
            bail!(
                "dataset.graph.eval_run requires source_format=eval_run, not {}",
                graph.source_format
            );
        }
        if graph.eval_run.is_some() && graph.cache_isolation.is_some() {
            bail!(
                "an eval-run binding carries its own cache-isolation policy; \
                 dataset.graph.cache_isolation has no effect and must be omitted"
            );
        }
        if matches!(
            graph.source_format,
            RecordedAgentSourceFormat::Codex
                | RecordedAgentSourceFormat::ClaudeCode
                | RecordedAgentSourceFormat::AiperfTrajectory
                | RecordedAgentSourceFormat::HarborAtif
        ) {
            // Whole-system replay admits tool execution for the shell
            // registry's families (trajectory/ATIF): their tool calls map to
            // the closed bash/poll/submit registry or refuse by name. Codex
            // and Claude sessions carry editor/browser/agent-internal tools
            // outside that registry and keep the blanket rejection.
            let shell_family = matches!(
                graph.source_format,
                RecordedAgentSourceFormat::AiperfTrajectory | RecordedAgentSourceFormat::HarborAtif
            );
            if graph.execute_tools && !shell_family {
                bail!(
                    "imported session sources reject dataset.graph.execute_tools=true, recorded sampling, and standard scenario"
                );
            }
            // Shell families record no task environment of their own; the
            // operator-supplied image is the only Docker environment they can
            // have and is reported honestly in topology facts. Codex/Claude
            // keep the rejection.
            if graph.tool_image.is_some() && !shell_family {
                bail!(
                    "dataset.graph.tool_image is incompatible with imported \
                     session source_format={}",
                    graph.source_format
                );
            }
            if graph.pinch_image.is_some() {
                bail!(
                    "dataset.graph.pinch_image is incompatible with imported \
                     session source_format={}",
                    graph.source_format
                );
            }
            if cfg.scenario.as_deref() == Some("recorded-agent-default") {
                bail!(
                    "scenario=recorded-agent-default is incompatible with imported \
                     session source_format={}",
                    graph.source_format
                );
            }
        }
        if matches!(
            graph.source_format,
            RecordedAgentSourceFormat::Hermes | RecordedAgentSourceFormat::ExoHermesSanityChecks
        ) {
            if graph.execute_tools {
                bail!(
                    "request-only source_format={} rejects dataset.graph.execute_tools=true",
                    graph.source_format
                );
            }
            for (field, is_present) in [
                ("tool_image", graph.tool_image.is_some()),
                ("pinch_image", graph.pinch_image.is_some()),
                (
                    "command_timeout_seconds",
                    graph.command_timeout_seconds.is_some(),
                ),
                ("include_subagents", graph.include_subagents.is_some()),
            ] {
                if is_present {
                    bail!(
                        "dataset.graph.{field} is incompatible with request-only source_format={}",
                        graph.source_format
                    );
                }
            }
            if graph.container_stop_timeout_seconds != 5.0 {
                bail!(
                    "dataset.graph.container_stop_timeout_seconds is incompatible with request-only source_format={}",
                    graph.source_format
                );
            }
            if graph.session_close_grace_seconds != 1.0 {
                bail!(
                    "dataset.graph.session_close_grace_seconds is incompatible with request-only source_format={}",
                    graph.source_format
                );
            }
            if cfg.scenario.as_deref() == Some("recorded-agent-default") {
                bail!(
                    "scenario=recorded-agent-default is incompatible with request-only source_format={}",
                    graph.source_format
                );
            }
        }
        if matches!(
            graph.source_format,
            RecordedAgentSourceFormat::Codex
                | RecordedAgentSourceFormat::MiniSweAgent
                | RecordedAgentSourceFormat::AiperfTrajectory
                | RecordedAgentSourceFormat::HarborAtif
        ) && graph.include_subagents.is_some()
        {
            bail!(
                "dataset.graph.include_subagents is only applicable to \
                 source_format=claude_code"
            );
        }
        if graph.atif_aggregated_steps != AtifAggregatedStepPolicy::Refuse
            && graph.source_format != RecordedAgentSourceFormat::HarborAtif
        {
            bail!(
                "dataset.graph.atif_aggregated_steps is only applicable to \
                 source_format=harbor_atif"
            );
        }
        if graph.source_format == RecordedAgentSourceFormat::HarborAtif
            && cfg
                .endpoint
                .as_ref()
                .map(|endpoint| endpoint.endpoint_type.0.as_str())
                != Some("chat")
        {
            bail!("Harbor ATIF imported replay requires endpoint type chat");
        }
        if graph.source_format == RecordedAgentSourceFormat::ClaudeCode
            && cfg
                .endpoint
                .as_ref()
                .map(|endpoint| endpoint.endpoint_type.0.as_str())
                != Some("messages")
        {
            bail!("Claude Code imported session replay requires endpoint type messages");
        }
        if graph.source_format == RecordedAgentSourceFormat::AiperfTrajectory
            && cfg
                .endpoint
                .as_ref()
                .map(|endpoint| endpoint.endpoint_type.0.as_str())
                != Some("chat")
        {
            bail!("aiperf_trajectory replay requires endpoint type chat");
        }
        for (field, value) in [
            (
                "container_stop_timeout_seconds",
                graph.container_stop_timeout_seconds,
            ),
            (
                "session_close_grace_seconds",
                graph.session_close_grace_seconds,
            ),
        ]
        .into_iter()
        .chain(
            graph
                .command_timeout_seconds
                .map(|value| ("command_timeout_seconds", value)),
        ) {
            if !value.is_finite() || value <= 0.0 {
                bail!("dataset.graph.{field} must be a positive finite number of seconds");
            }
        }
        if graph.tool_image.is_some() && !graph.execute_tools {
            bail!("dataset.graph.tool_image requires dataset.graph.execute_tools=true");
        }
        if graph.pinch_image.is_some() && !graph.execute_tools {
            bail!("dataset.graph.pinch_image requires dataset.graph.execute_tools=true");
        }
        if file
            .options
            .get("open_loop_replay")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
        {
            bail!(
                "dataset.options.open_loop_replay is incompatible with agent_recording; \
                 replay traces retain sequential tool dependencies"
            );
        }
        if graph.execute_tools && matches!(cfg.transport, Some(Transport::DryRun(_))) {
            bail!("dataset.graph.execute_tools=true is incompatible with transport.type=dry_run");
        }
        if graph.resume
            && cfg
                .runtime
                .as_ref()
                .is_some_and(|runtime| runtime.worker_groups > 1)
        {
            bail!(
                "dataset.graph.resume is incompatible with runtime.worker_groups > 1; \
                 recorded-agent resume requires one controller-owned worker group"
            );
        }
    }
    if let Some(metadata) = cfg.metadata.as_ref()
        && !matches!(
            metadata.endpoint_placement.as_str(),
            "co_located" | "remote" | "unknown"
        )
    {
        bail!("metadata.endpoint_placement must be co_located, remote, or unknown");
    }
    Ok(())
}

/// Whether the profiling phases resolve to the agentic-replay timing mode.
///
/// Mirrors Python `_is_agentic_replay` / `_phase_timing_mode`: the first
/// profiling phase's EXPLICIT `timing_mode` override wins; otherwise the
/// phase-type mapping is consulted — and no phase type ever maps to
/// agentic_replay, so a config without an explicit override is never agentic.
fn profiling_is_agentic_replay(cfg: &BenchmarkConfig) -> bool {
    match profiling_phases(cfg).next() {
        Some(first) => match first.common.timing_mode.as_deref() {
            Some(mode) => mode.eq_ignore_ascii_case(AGENTIC_REPLAY),
            // The phase-type mapping never yields agentic_replay.
            None => false,
        },
        None => false,
    }
}

/// Restrict accelerated cache warmup to a weka reconstruction run.
///
/// Ported from Python `validate_agentic_cache_warmup`, and kept keyed the same
/// way as the `resolve.rs` twin: BOTH weka arms consume the accelerated
/// cache-warmup substage — the trajectory arm through `lower_legacy_agentic`, the
/// graph arm through `build_pressure_recycle` in `graph_phase_runtime` — so
/// any resolved `replay_engine` accepts. Outside weka the value reaches no
/// consumer and is silently dropped, so an unguarded flag there is an invisible
/// no-op; reject it instead.
///
/// NOTE (ported-partial): Python resolves a named scenario's declared
/// `timing_mode` through the scenario registry (`get_scenario(...).timing_mode`)
/// and rejects the flag when that lock is not agentic_replay. That resolution is
/// a runtime-only registry lookup with no representation in the typed config, so
/// the scenario branch is DEFERRED here: when a `scenario` is set we return
/// `Ok`, leaving the scenario-lock check to the runtime scenario resolver. The
/// no-scenario branch (the fully config-time-checkable case) is ported exactly.
pub fn validate_agentic_cache_warmup(cfg: &BenchmarkConfig) -> Result<()> {
    let mut has_duration_limit = false;
    let mut has_requests_per_lane_limit = false;
    for phase in phases(cfg) {
        let common = &phase.common;
        has_duration_limit |= common.agentic_cache_warmup_duration.is_some();
        has_requests_per_lane_limit |= common.warmup_requests_per_lane.is_some();
        if common.warmup_requests_per_lane == Some(0) {
            bail!("warmup_requests_per_lane must be greater than 0");
        }
    }
    if has_duration_limit && has_requests_per_lane_limit {
        bail!(
            "agentic_cache_warmup_duration (--agentic-cache-warmup-duration) and \
             warmup_requests_per_lane (--warmup-requests-per-lane) are mutually exclusive; \
             author one warmup limit"
        );
    }
    let uses_warmup = has_duration_limit || has_requests_per_lane_limit;
    if !uses_warmup {
        return Ok(());
    }
    // Scenario-locked timing_mode is resolved from the scenario registry at
    // runtime, not at config time; defer that branch to the runtime resolver.
    if cfg.scenario.is_some() {
        return Ok(());
    }
    // WEKA defaults to trajectory. Explicit semantics or agentic timing also select
    // a reconstruction consumer; unrelated datasets must not acquire one by default.
    if cfg.replay_engine.is_none()
        && !profiling_is_agentic_replay(cfg)
        && !uses_trajectory_replay_engine(cfg)?
    {
        bail!(
            "--agentic-cache-warmup-duration requires a weka reconstruction run \
             (--replay-engine, or a scenario that locks one); neither weka arm \
             lowers this run, so the accelerated cache-warmup substage reaches no \
             consumer."
        );
    }
    Ok(())
}

/// Reject stream configurations whose other authored sections cannot hold.
///
/// This is the raise-only offline pass: it never rewrites. Each rejection names
/// the feature that is structurally incompatible with an unbounded source, not
/// merely unimplemented.
///
/// [`validate`] runs this as part of the shared cross-field pass, so every
/// prepared canonical run is checked here.
pub fn validate_dataset_streams(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(streams) = cfg.dataset_streams.as_ref() else {
        ensure!(
            cfg.shadow_replay.is_none(),
            "shadow_replay requires dataset_streams"
        );
        return Ok(());
    };
    ensure!(
        cfg.datasets.as_ref().is_none_or(|d| d.is_empty()),
        "datasets and dataset_streams are mutually exclusive; author exactly one"
    );
    ensure!(
        cfg.shadow_replay.is_some(),
        "dataset_streams requires shadow_replay"
    );
    ensure!(
        !streams.items.is_empty(),
        "dataset_streams.items must contain at least one stream"
    );
    // Accuracy grades a complete, finite, ground-truth-labelled dataset. A
    // stream has no complete input, so a stream accuracy score would silently
    // grade a prefix.
    ensure!(
        cfg.accuracy.is_none(),
        "accuracy benchmarking requires a finite dataset and is not supported with dataset_streams"
    );
    // Resident exporters read the whole authored dataset or the whole recorded
    // trace before emitting. Per-record exporters (`records_path`,
    // `records_csv_path`, `records_parquet_path`, `raw_path`) append per record
    // and are exactly the streaming-compatible output shape, so they stay
    // accepted.
    if let Some(artifacts) = cfg.artifacts.as_ref() {
        for (field, is_set) in [
            (
                "artifacts.dataset_analysis_path",
                artifacts.dataset_analysis_path.is_some(),
            ),
            (
                "artifacts.graph_tool_time_path",
                artifacts.graph_tool_time_path.is_some(),
            ),
            (
                "artifacts.graph_trace_summary_path",
                artifacts.graph_trace_summary_path.is_some(),
            ),
            (
                "artifacts.graph_replay_metrics_path",
                artifacts.graph_replay_metrics_path.is_some(),
            ),
            (
                "artifacts.graph_replay_provenance_path",
                artifacts.graph_replay_provenance_path.is_some(),
            ),
        ] {
            ensure!(
                !is_set,
                "{field} requires the complete dataset resident and is not supported with \
                 dataset_streams"
            );
        }
    }
    // The authoring-time twin of `StreamingReliabilityPolicyV2::validate_outer`.
    // Both must hold: this one names the Config-v2 field path, the protocol-v2
    // one names the wire. Neither may be dropped in favor of the other.
    let reliability = &streams.reliability;
    let has_retries = reliability.partition_retry_limit > 0
        || reliability.endpoint_retry_limit > 0
        || reliability.export_retry_limit > 0;
    ensure!(
        !(has_retries && reliability.retry_backoff_ms == 0),
        "dataset_streams.reliability.retry_backoff_ms must be positive when any retry limit is \
         nonzero"
    );
    // `Duration::from_millis` never overflows, but the nanosecond conversion the
    // retry owner performs does; refuse it where the field name is still known.
    ensure!(
        reliability.retry_backoff_ms <= u64::MAX / 1_000_000,
        "dataset_streams.reliability.retry_backoff_ms {} is not representable as a duration",
        reliability.retry_backoff_ms
    );
    Ok(())
}

/// Refuse a `conversation_id` authored together with `previous_response_id`.
///
/// The agentic gateway refuses a `response.create` that carries both fields in
/// the same frame. Raise this at authoring time — the two identifiers
/// select mutually exclusive conversation lifecycle models.
///
/// The fields live in `endpoint.extra`, which the Responses WebSocket dialect
/// merges into every `response.create` body.
pub fn validate_conversation_previous_response_mutex(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(endpoint) = cfg.endpoint.as_ref() else {
        return Ok(());
    };
    // Only the responses endpoint type merges `endpoint.extra` into a
    // `response.create` event frame; realtime uses its own wire shape.
    if endpoint.endpoint_type.0 != "responses" {
        return Ok(());
    }
    let extra = &endpoint.extra;
    let has_conversation = extra.contains_key("conversation_id");
    let has_previous_response = extra.contains_key("previous_response_id");
    if has_conversation && has_previous_response {
        bail!(
            "endpoint.extra specifies both 'conversation_id' and 'previous_response_id' — \
             the agentic gateway refuses a response.create carrying both fields. \
             Author exactly one: a conversation_id starts a fresh conversation, \
             a previous_response_id continues an existing one."
        );
    }
    Ok(())
}

/// The `agent:` block's static invariants (WorkloadKind::Agent).
///
/// These are the config-local refusals of the agent workload's refusal list;
/// the run-context refusals (the `validate_chat_capture` capture table over the
/// prepared endpoint profiles, controller-owned dispatch) live at the engine's
/// workload validation seam, so there is exactly one capture refusal table.
/// Runs without an `agent:` block and without an `agent_tasks` dataset return
/// unchanged.
fn validate_agent(cfg: &BenchmarkConfig) -> Result<()> {
    let has_agent_tasks = cfg
        .datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|dataset| matches!(dataset, Dataset::AgentTasks(_)));
    let Some(agent) = cfg.agent.as_ref() else {
        ensure!(
            !has_agent_tasks,
            "datasets with type: agent_tasks require the agent: block (the workload selector)"
        );
        return Ok(());
    };

    ensure!(
        agent.kind == AgentKind::Native,
        "agent.kind: external runs an authored command under `aiperf eval`; \
         `aiperf profile` runs native preset agents only"
    );
    // The agent block is the workload selector; the other selecting blocks
    // contradict it.
    ensure!(
        cfg.accuracy.is_none(),
        "agent and accuracy are separate workload selectors; author exactly one"
    );
    ensure!(
        cfg.dataset_streams.is_none() && cfg.shadow_replay.is_none(),
        "agent runs take a datasets entry of type: agent_tasks, not dataset_streams/shadow_replay"
    );
    ensure!(
        cfg.models
            .as_ref()
            .is_some_and(|models| !models.items.is_empty()),
        "an agent run requires cfg.models: the session envelope's wire model"
    );
    // One endpoint: every session runs against the default endpoint profile,
    // so a named override profile would be validated yet never loaded.
    ensure!(
        cfg.endpoint_profiles.is_empty(),
        "agent runs drive the default endpoint only in this release; remove endpoint_profiles \
         (an A/B over endpoint profiles is `aiperf eval run`'s)"
    );
    // The task corpus pairing: exactly one agent_tasks dataset, and nothing
    // else. The agent block selects the workload; the corpus feeds it.
    let datasets = cfg.datasets.as_deref().unwrap_or_default();
    ensure!(
        datasets.len() == 1 && matches!(datasets.first(), Some(Dataset::AgentTasks(_))),
        "an agent run requires exactly one dataset of type: agent_tasks"
    );

    // Phase shapes: closed-loop concurrency and rate phases only. A rate phase
    // reads as the session-ARRIVAL rate for this workload.
    let phases = cfg.phases.as_deref().unwrap_or_default();
    ensure!(
        !phases.is_empty(),
        "an agent run requires at least one phase (concurrency or a rate phase)"
    );
    for phase in phases {
        ensure!(
            !matches!(
                phase.kind,
                PhaseKind::UserCentric { .. } | PhaseKind::FixedSchedule { .. }
            ),
            "agent phases refuse user_centric and fixed_schedule types (phase {:?})",
            phase.common.name
        );
        ensure!(
            infer_phase_role(&phase.common.name, phase.common.kind) != Some(PhaseRole::Warmup),
            "agent phases refuse the warmup role (phase {:?})",
            phase.common.name
        );
        ensure!(
            !phase.common.sessions.is_some_and(PhaseSessions::is_all),
            "agent phases refuse sessions: all because dataset-sized task admission is not \
             supported; use a numeric sessions bound or duration (phase {:?})",
            phase.common.name
        );
        ensure!(
            phase.common.prefill_concurrency.is_none() && phase.common.prefill_ramp.is_none(),
            "agent phases refuse prefill_concurrency and prefill_ramp (phase {:?}): an agent \
             turn's prefill slot cannot be held across a tool call without starving other \
             sessions",
            phase.common.name
        );
        ensure!(
            phase.common.adaptive_scale.is_none(),
            "agent phases refuse adaptive_scale (phase {:?}): its controller retunes request \
             concurrency and rate, while an agent phase admits whole sessions",
            phase.common.name
        );
        ensure!(
            phase.common.cancellation.is_none(),
            "agent phases refuse cancellation (phase {:?}): a policy-cancelled model call \
             would end its whole session, misread as a phase-end stop or a provider failure",
            phase.common.name
        );
    }

    if cfg
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.worker_groups > 1)
    {
        ensure!(
            crate::config::model::resolve_dispatch(cfg)
                == crate::config::model::DispatchMode::Centralized,
            "distributed agent runs require runtime.dispatch: centralized; independent \
             session admission remains single-host"
        );
        ensure!(
            cfg.phases
                .as_ref()
                .is_some_and(|phases| phases.iter().all(|phase| phase.common.requests.is_none())),
            "controller-owned agent phases refuse requests bounds: requests count model calls, \
             not session credits; use sessions or duration"
        );
        ensure!(
            cfg.phases.as_ref().is_some_and(|phases| phases
                .iter()
                .all(|phase| phase.common.failed_request_threshold.is_none())),
            "controller-owned agent phases refuse failed_request_threshold: it counts failed model calls, not failed session credits"
        );
    }

    ensure!(
        !matches!(cfg.transport, Some(Transport::DryRun(_))),
        "the dry-run transport is refused for agent runs: a dry run admits no live \
         agent sessions (dry-run routing is refused for agents)"
    );

    // Limits and sampling numerics.
    ensure!(
        agent.limits.model_calls > 0,
        "agent.limits.model_calls must be positive"
    );
    ensure!(
        agent.sampling.temperature.is_finite() && agent.sampling.temperature >= 0.0,
        "agent.sampling.temperature must be finite and non-negative"
    );
    ensure!(
        agent.sampling.max_output_tokens > 0,
        "agent.sampling.max_output_tokens must be positive"
    );
    if let Some(wall) = agent.limits.wall_time_seconds {
        ensure!(
            wall.is_finite() && wall > 0.0,
            "agent.limits.wall_time_seconds must be finite and positive"
        );
    }
    if let Some(timeout) = agent.limits.command_timeout_seconds {
        ensure!(
            timeout.is_finite() && timeout > 0.0,
            "agent.limits.command_timeout_seconds must be finite and positive"
        );
    }
    if let Some(context) = agent.limits.context_tokens {
        ensure!(context > 0, "agent.limits.context_tokens must be positive");
    }
    if let Some(streak) = agent.limits.consecutive_format_errors {
        ensure!(
            streak > 0,
            "agent.limits.consecutive_format_errors must be positive"
        );
    }
    if let Some(delegation) = &agent.delegation {
        for (field, value) in [
            ("max_depth", delegation.max_depth),
            ("max_live", delegation.max_live),
            ("max_total", delegation.max_total),
            ("child_model_calls", delegation.child_model_calls),
        ] {
            ensure!(value > 0, "agent.delegation.{field} must be positive");
        }
    }

    // The environment and the preset must agree: the echo preset's tools run
    // in-process (a sandbox is never used); the aiperf-shell presets' bash/editor tools
    // dispatch into a sandbox.
    let environment = &agent.environment;
    match environment.kind {
        AgentEnvironmentKind::None => {
            ensure!(
                environment.image.is_none() && !environment.allow_docker,
                "agent.environment.kind: none refuses image and allow_docker"
            );
            ensure!(
                environment.workdir.is_none()
                    && environment.user.is_none()
                    && environment.cpus_millis.is_none()
                    && environment.memory_bytes.is_none(),
                "agent.environment.kind: none refuses workdir, user, cpus_millis and memory_bytes"
            );
            ensure!(
                agent.preset == AgentPresetId::Echo,
                "agent.environment.kind: none runs only the environment-free echo preset; \
                 the aiperf-shell presets dispatch bash/editor tools into a sandbox"
            );
        }
        AgentEnvironmentKind::Docker => {
            // Docker sandboxes under `aiperf profile` sit behind this
            // explicit opt-in.
            ensure!(
                environment.allow_docker,
                "agent.environment.kind: docker requires the explicit opt-in \
                 agent.environment.allow_docker: true (one sealed \
                 container per live session, --network none, no credentials)"
            );
            ensure!(
                environment
                    .image
                    .as_deref()
                    .is_some_and(|image| !image.trim().is_empty()),
                "agent.environment.kind: docker requires an image"
            );
            ensure!(
                environment
                    .workdir
                    .as_deref()
                    .is_none_or(|workdir| workdir.starts_with('/')),
                "agent.environment.workdir must be an absolute path"
            );
            ensure!(
                agent.preset != AgentPresetId::Echo,
                "the echo preset's tools run in-process; environment.kind: docker needs \
                 a sandboxed preset (aiperf-shell-v1 or aiperf-shell-editor-v1)"
            );
            ensure!(
                agent.delegation.is_none(),
                "the aiperf-shell presets offer no delegate tool; remove agent.delegation"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::model::dataset::{RecordedAgentGraphConfig, RecordedAgentSourceFormat};
    use serde_json::json;

    /// Build a `BenchmarkConfig` from a JSON value, panicking on decode error.
    fn cfg(value: serde_json::Value) -> BenchmarkConfig {
        serde_json::from_value(value).expect("decode BenchmarkConfig")
    }

    /// A minimal valid single-profiling-phase config.
    fn valid_value() -> serde_json::Value {
        json!({
            "endpoint": {
                "urls": ["http://localhost:8000"],
                "type": "chat",
                "url_strategy": "round_robin",
                "streaming": true,
                "per_chunk_usage": false,
                "polling_interval_seconds": 0.1,
                "proxy_from_env": false,
                "use_legacy_max_tokens": false,
                "use_server_token_count": false,
                "timeout_seconds": 60.0,
                "connection_reuse": "pooled",
                "ssl_verify": true,
                "connection_limit": 100,
                "keepalive_timeout": 60.0,
                "download_video_content": false,
                "extra": {},
                "headers": {},
                "http2": false,
                "wait_for_model_timeout": 60.0,
                "wait_for_model_interval": 1.0,
                "wait_for_model_mode": "models"
            },
            "phases": [
                {
                    "name": "profiling",
                    "kind": "profiling",
                    "exclude_from_results": false,
                    "seamless": false,
                    "requests": 100,
                    "type": "concurrency",
                    "concurrency": 8
                }
            ]
        })
    }

    #[test]
    fn content_server_rejects_the_simulated_dry_run_clock() {
        let default_clock = crate::clock::dry_run::DryRunClock::default();
        for (clock, is_virtual) in [
            (None, default_clock.is_virtual()),
            (
                Some("sim"),
                crate::clock::dry_run::DryRunClock::Sim.is_virtual(),
            ),
            (
                Some("real"),
                crate::clock::dry_run::DryRunClock::Real.is_virtual(),
            ),
        ] {
            let mut value = valid_value();
            value["content_server"] = json!({
                "enabled": true,
                "host": "127.0.0.1",
                "port": 8090,
                "max_tracked_records": 10000,
                "content_dir": null
            });
            value["transport"] = json!({"type": "dry_run"});
            if let Some(clock) = clock {
                value["transport"]["clock"] = json!(clock);
            }
            let result = validate(&cfg(value));
            if is_virtual {
                let error = result.expect_err("simulated clock must be refused");
                assert_eq!(
                    error.to_string(),
                    "content_server is incompatible with transport.type=dry_run and \
                     transport.clock=sim (the default) because the simulated runtime disables Tokio \
                     timers; set transport.clock=real (--dry-run-clock real) or disable content_server \
                     (--no-content-server)"
                );
            } else {
                result.expect("the real clock admits the content server");
            }
        }

        let mut value = valid_value();
        value["content_server"] = json!({
            "enabled": true,
            "host": "127.0.0.1",
            "port": 8090,
            "max_tracked_records": 10000,
            "content_dir": null
        });
        value["transport"] = json!({"type": "dry_run", "clock": "not-a-clock"});
        validate(&cfg(value.clone())).expect("unknown clocks remain owned by transport decoding");

        value["transport"] = json!({"type": "dry_run", "clock": "sim"});
        value["content_server"]["enabled"] = json!(false);
        validate(&cfg(value)).expect("a disabled content server imposes no clock restriction");
    }

    #[test]
    fn clustered_arrivals_validate_all_parameters_at_the_config_boundary() {
        for (kind, fields) in [
            (
                "neyman_scott",
                json!({"cluster_size": 0.25, "cluster_span": 0.5}),
            ),
            (
                "bartlett_lewis",
                json!({"cluster_size": 1.0, "cluster_span": 0.5}),
            ),
            (
                "cox",
                json!({"intensity_shape": 0.25, "intensity_interval": 0.5}),
            ),
        ] {
            let mut value = valid_value();
            value["phases"][0]["type"] = json!(kind);
            value["phases"][0]["rate"] = json!(5.0);
            value["phases"][0]
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            validate(&cfg(value)).unwrap();
        }
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for kind in [
                PhaseKind::NeymanScott {
                    rate: invalid,
                    concurrency: None,
                    cluster_size: 10.0,
                    cluster_span: 1.0,
                },
                PhaseKind::NeymanScott {
                    rate: 5.0,
                    concurrency: None,
                    cluster_size: invalid,
                    cluster_span: 1.0,
                },
                PhaseKind::NeymanScott {
                    rate: 5.0,
                    concurrency: None,
                    cluster_size: 10.0,
                    cluster_span: invalid,
                },
                PhaseKind::BartlettLewis {
                    rate: invalid,
                    concurrency: None,
                    cluster_size: 10.0,
                    cluster_span: 1.0,
                },
                PhaseKind::BartlettLewis {
                    rate: 5.0,
                    concurrency: None,
                    cluster_size: invalid,
                    cluster_span: 1.0,
                },
                PhaseKind::BartlettLewis {
                    rate: 5.0,
                    concurrency: None,
                    cluster_size: 10.0,
                    cluster_span: invalid,
                },
                PhaseKind::Cox {
                    rate: invalid,
                    concurrency: None,
                    intensity_shape: 1.0,
                    intensity_interval: 1.0,
                },
                PhaseKind::Cox {
                    rate: 5.0,
                    concurrency: None,
                    intensity_shape: invalid,
                    intensity_interval: 1.0,
                },
                PhaseKind::Cox {
                    rate: 5.0,
                    concurrency: None,
                    intensity_shape: 1.0,
                    intensity_interval: invalid,
                },
            ] {
                let mut config = cfg(valid_value());
                config.phases.as_mut().unwrap()[0].kind = kind;
                let error = validate(&config).unwrap_err().to_string();
                assert!(error.contains("Phase 'profiling'"), "{error}");
                assert!(error.contains("positive and finite"), "{error}");
            }
        }
        let mut config = cfg(valid_value());
        config.phases.as_mut().unwrap()[0].kind = PhaseKind::BartlettLewis {
            rate: 5.0,
            concurrency: None,
            cluster_size: 0.5,
            cluster_span: 1.0,
        };
        assert!(
            validate(&config)
                .unwrap_err()
                .to_string()
                .contains("at least 1")
        );
    }

    #[test]
    fn gamma_smoothness_requires_finite_positive_values() {
        for smoothness in [None, Some(f64::MIN_POSITIVE), Some(0.5), Some(2.0)] {
            let mut config = cfg(valid_value());
            config.phases.as_mut().expect("phases")[0].kind = PhaseKind::Gamma {
                rate: 5.0,
                concurrency: None,
                smoothness,
            };
            assert!(validate(&config).is_ok(), "{smoothness:?}");
        }
        for smoothness in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut config = cfg(valid_value());
            config.phases.as_mut().expect("phases")[0].kind = PhaseKind::Gamma {
                rate: 5.0,
                concurrency: None,
                smoothness: Some(smoothness),
            };
            assert_eq!(
                validate(&config).expect_err("invalid shape").to_string(),
                "Phase 'profiling': smoothness must be finite and greater than 0"
            );
        }
    }

    #[test]
    fn end_conversation_on_truncation_is_refused_on_a_graph_format_dataset() {
        let mut config = cfg(valid_value());
        config.datasets = Some(vec![
            serde_json::from_value(json!({
                "type": "file",
                "path": "/tmp/weka-traces",
                "format": "weka_trace",
                "sampling": "sequential",
                "options": {},
                "end_conversation_on_truncation": true,
            }))
            .expect("weka_trace dataset"),
        ]);
        let error = validate(&config).expect_err("a graph-format dataset must refuse the flag");
        assert_eq!(
            error.to_string(),
            "end_conversation_on_truncation (--end-conversation-on-truncation) is not supported \
             for DAG datasets or agentic replay; pass --no-end-conversation-on-truncation."
        );
    }

    /// A minimal valid graph-format dataset value.
    fn graph_dataset_value() -> serde_json::Value {
        json!([{
            "type": "file",
            "path": "/tmp/graph.jsonl",
            "format": "dag_jsonl",
            "sampling": "sequential",
            "options": {},
        }])
    }

    #[test]
    fn graph_run_refuses_non_round_robin_model_strategy() {
        // The graph executor refuses a non-`round_robin` selection at
        // `validate_graph_request`; static validation must refuse it too.
        let mut value = valid_value();
        value["datasets"] = graph_dataset_value();
        value["models"] = json!({"strategy": "random", "items": [{"name": "m"}]});
        let error = validate_graph_execution_contract(&cfg(value))
            .expect_err("a graph run refuses random model selection");
        assert_eq!(
            error.to_string(),
            "authored graph runs require round_robin model selection"
        );

        let mut value = valid_value();
        value["datasets"] = graph_dataset_value();
        value["models"] = json!({"strategy": "round_robin", "items": [{"name": "m"}]});
        validate_graph_execution_contract(&cfg(value)).expect("round_robin is admitted");
    }

    #[test]
    fn graph_run_refuses_user_centric_phase() {
        // `validate_graph_phases` refuses any phase kind outside its allowlist;
        // `user_centric` is the one authored kind it excludes.
        let mut value = valid_value();
        value["datasets"] = graph_dataset_value();
        value["phases"] = json!([{
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "requests": 100,
            "type": "user_centric",
            "rate": 1.0,
            "users": 4
        }]);
        let error = validate_graph_execution_contract(&cfg(value))
            .expect_err("a graph run refuses a user_centric phase");
        assert!(
            error.to_string().contains("must use concurrency"),
            "{error}"
        );
    }

    #[test]
    fn graph_run_refuses_non_round_robin_model_strategy_through_validate() {
        // Prove the rule is reachable from the full `validate()` pass on a
        // realistic agent_recording graph, not only from the helper.
        let mut value = valid_value();
        value["datasets"] = recorded_agent_dataset(json!({}), json!({}));
        // A complete weighted selection, so the graph rule (not the weight
        // completeness rule in `validate_models`) is the refusal under test.
        value["models"] = json!({
            "strategy": "weighted",
            "items": [{"name": "m", "weight": 1.0}],
        });
        let error = validate(&cfg(value)).expect_err("validate refuses weighted graph selection");
        assert_eq!(
            error.to_string(),
            "authored graph runs require round_robin model selection"
        );
    }

    #[test]
    fn graph_execution_contract_leaves_non_graph_runs_alone() {
        // The same shape on a scheduled (non-graph) dataset stays admitted, so
        // the rule cannot become a false refusal for ordinary runs.
        let mut value = valid_value();
        value["models"] = json!({"strategy": "random", "items": [{"name": "m"}]});
        validate_graph_execution_contract(&cfg(value))
            .expect("a non-graph run keeps random model selection");
    }

    #[test]
    fn graph_execution_contract_exempts_the_trajectory_weka_lowering() {
        // Trajectory WEKA lowers to a `PreparedLinear` plan, so execution never
        // calls `validate_graph_request` for it. A shape the trajectory arm runs
        // must stay admitted: refusing it stops a working benchmark.
        let mut value = valid_value();
        value["datasets"] = json!([{
            "type": "file",
            "path": "/tmp/weka-traces",
            "format": "weka_trace",
            "sampling": "sequential",
            "options": {},
        }]);
        value["models"] = json!({"strategy": "random", "items": [{"name": "m"}]});
        // No `replay_engine` selector: WEKA defaults to the trajectory engine.
        validate(&cfg(value.clone())).expect("trajectory WEKA keeps random model selection");

        value["phases"] = json!([{
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "requests": 100,
            "type": "user_centric",
            "rate": 1.0,
            "users": 4,
            "concurrency": 8
        }]);
        validate(&cfg(value.clone())).expect("trajectory WEKA keeps a user_centric phase");

        // The direct graph arm still refuses both: it does reach those guards.
        // Reset the model strategy first so the phase rule is the first error.
        value["replay_engine"] = json!("graph");
        value["models"] = json!({"strategy": "round_robin", "items": [{"name": "m"}]});
        let error = validate(&cfg(value.clone())).expect_err("graph arm refuses user_centric");
        assert!(
            error.to_string().contains("must use concurrency"),
            "{error}"
        );
        value["phases"] = valid_value()["phases"].clone();
        value["models"] = json!({"strategy": "random", "items": [{"name": "m"}]});
        let error = validate(&cfg(value)).expect_err("graph arm refuses random selection");
        assert_eq!(
            error.to_string(),
            "authored graph runs require round_robin model selection"
        );
    }

    #[test]
    fn graph_fixed_schedule_format_guard_includes_warmup() {
        for format in super::super::model::workload_kind::builtin_graph_formats() {
            for warmup in [false, true] {
                let mut value = valid_value();
                value["datasets"] = graph_dataset_value();
                value["datasets"][0]["format"] = json!(format);
                value["replay_engine"] = json!("graph");
                let fixed = json!({
                    "name": if warmup { "warmup" } else { "profiling" },
                    "kind": if warmup { "warmup" } else { "profiling" },
                    "exclude_from_results": warmup,
                    "seamless": false,
                    "requests": 1,
                    "type": "fixed_schedule",
                    "auto_offset": true
                });
                value["phases"] = if warmup {
                    json!([fixed, valid_value()["phases"][0].clone()])
                } else {
                    json!([fixed])
                };
                let result = validate_graph_execution_contract(&cfg(value));
                if warmup && *format == "dag_jsonl" {
                    assert_eq!(
                        result
                            .expect_err("a dag_jsonl warmup cannot replay recorded timestamps")
                            .to_string(),
                        format!("{DAG_WARMUP_FIXED_SCHEDULE_REFUSAL} (phase 0)")
                    );
                } else if matches!(*format, "weka_trace" | "tracelab" | "dag_jsonl") {
                    result.expect("absolute-start formats admit any fixed-schedule phase");
                } else {
                    assert_eq!(
                        result
                            .expect_err("other formats cannot anchor fixed starts")
                            .to_string(),
                        format!(
                            "graph fixed_schedule requires a format whose recorded starts \
                             are absolute (weka_trace, tracelab, or a timestamped dag_jsonl); \
                             {format:?} cannot honor a recorded timeline"
                        )
                    );
                }
            }
        }
    }

    #[test]
    fn graph_run_refuses_fixed_schedule_trace_filtering() {
        // `validate_graph_phases` refuses start/end offsets on a recorded fixed
        // schedule: the graph arm anchors each root at its recorded offset.
        let mut value = valid_value();
        value["datasets"] = json!([{
            "type": "file",
            "path": "/tmp/trace.jsonl",
            "format": "tracelab",
            "sampling": "sequential",
            "options": {},
        }]);
        value["phases"] = json!([{
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "requests": 100,
            "type": "fixed_schedule",
            "auto_offset": false,
            "start_offset": 1
        }]);
        let error = validate(&cfg(value.clone()))
            .expect_err("a graph run refuses fixed_schedule trace filtering");
        assert_eq!(
            error.to_string(),
            "graph phase 0 fixed_schedule start_offset/end_offset trace filtering is not \
             supported on the graph arm; author the offsets on the dataset or remove them"
        );

        value["phases"][0]["start_offset"] = serde_json::Value::Null;
        value["phases"][0]["rate_ramp"] = json!({"duration": 1.0, "strategy": "linear"});
        let error = validate(&cfg(value.clone()))
            .expect_err("a graph run refuses a ramp on a fixed schedule");
        assert_eq!(
            error.to_string(),
            "graph phase 0 fixed_schedule phases own their arrival timing and do not accept ramps"
        );

        value["phases"][0]
            .as_object_mut()
            .expect("phase object")
            .remove("rate_ramp");
        validate_graph_execution_contract(&cfg(value))
            .expect("a fixed schedule without offsets or ramps is admitted");
    }

    #[test]
    fn graph_run_refuses_rate_ramp_without_a_rate() {
        // `validate_graph_phases` refuses a rate ramp on a phase that authors
        // no request rate; `concurrency` authors none.
        let mut value = valid_value();
        value["datasets"] = graph_dataset_value();
        value["phases"][0]["rate_ramp"] = json!({"duration": 1.0, "strategy": "linear"});
        let error = validate(&cfg(value.clone()))
            .expect_err("a graph run refuses a rate ramp on a concurrency phase");
        assert_eq!(
            error.to_string(),
            "graph phase 0 rate_ramp requires a rate-controlled phase"
        );

        value["phases"][0] = json!({
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "requests": 100,
            "type": "constant",
            "rate": 10.0,
            "rate_ramp": {"duration": 1.0, "strategy": "linear"}
        });
        validate_graph_execution_contract(&cfg(value))
            .expect("a rate-controlled phase keeps its rate ramp");
    }

    #[test]
    fn graph_ramps_require_their_authored_targets() {
        for (ramp, target, message) in [
            ("concurrency_ramp", "concurrency", "a concurrency target"),
            ("prefill_ramp", "prefill_concurrency", "prefill_concurrency"),
        ] {
            let mut value = valid_value();
            value["datasets"] = graph_dataset_value();
            value["phases"][0] = json!({
                "name": "profiling", "kind": "profiling",
                "exclude_from_results": false, "seamless": false,
                "type": "constant", "rate": 10.0, "requests": 1,
                ramp: {"duration": 1.0, "strategy": "linear"}
            });
            let error = validate(&cfg(value.clone())).expect_err("ramp needs its target");
            assert_eq!(
                error.to_string(),
                format!("graph phase 0 {ramp} requires {message}")
            );
            value["phases"][0][target] = json!(4);
            validate(&cfg(value)).expect("the same ramp with its target is valid");
        }
        let mut value = valid_value();
        value["datasets"] = graph_dataset_value();
        value["phases"][0] = json!({
            "name": "profiling", "exclude_from_results": false, "seamless": false,
            "type": "source_paced", "concurrency": 4, "requests": 1,
            "concurrency_ramp": {"duration": 1.0, "strategy": "linear"}
        });
        let error = validate_graph_execution_contract(&cfg(value))
            .expect_err("a source-paced stream cap is not a concurrency-ramp target");
        assert_eq!(
            error.to_string(),
            "graph phase 0 concurrency_ramp requires a concurrency target"
        );
    }

    #[test]
    fn graph_handoff_warmup_accepts_seamless_and_drained_transitions() {
        for cache_pressure in [false, true] {
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(json!({}), json!({}));
            let mut warmup = valid_value()["phases"][0].clone();
            warmup["name"] = json!("priming");
            warmup["kind"] = json!("warmup");
            warmup["exclude_from_results"] = json!(true);
            if cache_pressure {
                warmup["agentic_cache_warmup_duration"] = json!(1.0);
                // `validate_agentic_cache_warmup` runs first and refuses the
                // duration on a run with no reconstruction consumer, so select
                // the graph arm the handoff rule below actually guards.
                value["replay_engine"] = json!("graph");
            } else {
                warmup.as_object_mut().unwrap().remove("requests");
            }
            let mut profiling = valid_value()["phases"][0].clone();
            profiling["seamless"] = json!(true);
            value["phases"] = json!([warmup, profiling]);
            validate(&cfg(value.clone())).expect("warmup drain permits a seamless successor");
            value["phases"][1]["seamless"] = json!(false);
            validate(&cfg(value.clone())).expect("drained handoff is valid");
            value["phases"][1]["seamless"] = json!(true);
            value["phases"][0]["agentic_cache_warmup_duration"] = serde_json::Value::Null;
            value["phases"][0]["requests"] = json!(1);
            validate(&cfg(value)).expect("bounded warmup without handoff may be seamless");
        }
    }

    #[test]
    fn recorded_agent_playback_output_refuses_multiple_worker_groups() {
        let mut config = cfg(valid_value());
        config.datasets = Some(
            serde_json::from_value(recorded_agent_dataset(
                json!({"playback_output": "/tmp/playback"}),
                json!({}),
            ))
            .expect("agent_recording dataset"),
        );
        config.runtime = Some(super::super::model::runtime::Runtime {
            worker_groups: 2,
            ..Default::default()
        });
        let error = validate(&config).expect_err("playback output needs one worker group");
        assert!(error.to_string().contains("playback_output"), "{error}");

        config.runtime.as_mut().unwrap().worker_groups = 1;
        validate(&config).expect("one worker group is admitted");
    }

    #[test]
    fn static_accuracy_does_not_inherit_graph_playback_worker_limits() {
        use super::super::model::workload_kind::{WorkloadKind, workload_kind};

        let mut value = valid_value();
        value["datasets"] =
            recorded_agent_dataset(json!({"playback_output": "/tmp/playback"}), json!({}));
        value["accuracy"] = json!({"benchmark": "mmlu", "verbose": false});
        let mut config = cfg(value);
        config.runtime = Some(super::super::model::runtime::Runtime {
            worker_groups: 2,
            ..Default::default()
        });
        assert_eq!(workload_kind(&config), WorkloadKind::StaticAccuracy);
        validate(&config).expect("accuracy lowering discards graph playback authoring");
        config.accuracy = None;
        assert_eq!(workload_kind(&config), WorkloadKind::Graph);
        let error = validate(&config).expect_err("the direct graph twin still refuses capture");
        assert_eq!(
            error.to_string(),
            "dataset.graph.playback_output is incompatible with runtime.worker_groups > 1; \
             recorded-agent playback output requires one worker group"
        );
    }

    #[test]
    fn playback_output_refusal_keeps_the_baseline_dataset_error_first() {
        // The playback rule is native-only; it must not preempt a ported rule's
        // baseline first error. `dataset.entries: 0` stays the first refusal.
        let mut config = cfg(valid_value());
        let mut dataset =
            recorded_agent_dataset(json!({"playback_output": "/tmp/playback"}), json!({}));
        dataset[0]["entries"] = json!(0);
        config.datasets = Some(serde_json::from_value(dataset).expect("agent_recording dataset"));
        config.runtime = Some(super::super::model::runtime::Runtime {
            worker_groups: 2,
            ..Default::default()
        });
        let error = validate(&config).expect_err("entries=0 is refused");
        assert_eq!(error.to_string(), "dataset.entries must be at least 1");
    }

    #[test]
    fn end_conversation_on_truncation_is_refused_on_scenario_locked_agentic_replay() {
        for scenario in ["agentx", "inferencex-agentx-mvp"] {
            let mut config = cfg(valid_value());
            config.scenario = Some(scenario.to_owned());
            config.datasets = Some(vec![
                serde_json::from_value(json!({
                    "type": "synthetic",
                    "sampling": "sequential",
                    "turn_delay_ratio": 1.0,
                    "prompts": {"batch_size": 1, "random_corpus_style": "vllm", "isl": {"mean": 8}, "osl": {"mean": 4}},
                    "end_conversation_on_truncation": true,
                }))
                .expect("synthetic dataset"),
            ]);
            let error =
                validate(&config).expect_err("scenario-locked agentic replay must refuse the flag");
            assert_eq!(
                error.to_string(),
                "end_conversation_on_truncation (--end-conversation-on-truncation) is not \
                 supported for DAG datasets or agentic replay; pass \
                 --no-end-conversation-on-truncation."
            );
        }
    }

    #[test]
    fn zero_worker_counts_are_refused_instead_of_floored() {
        for (workers, workers_min, field) in [
            (Some(0), None, "runtime.workers"),
            (None, Some(0), "runtime.workers_min"),
            (Some(0), Some(0), "runtime.workers"),
        ] {
            let mut config = cfg(valid_value());
            config.runtime = Some(super::super::model::runtime::Runtime {
                workers,
                workers_min,
                ..Default::default()
            });
            let error = validate(&config).expect_err("zero is not an automatic worker count");
            assert!(error.to_string().contains(field), "{error}");
            assert!(error.to_string().contains("at least 1"), "{error}");
        }
    }

    #[test]
    fn failed_request_threshold_requires_a_finite_unit_interval() {
        for threshold in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut config = cfg(valid_value());
            config.phases.as_mut().expect("phases")[0]
                .common
                .failed_request_threshold = Some(threshold);
            let error = validate(&config).expect_err("invalid failure threshold must be refused");
            assert!(
                error
                    .to_string()
                    .contains("failed_request_threshold must be finite and in [0.0, 1.0]"),
                "{error}"
            );
        }
        for threshold in [0.0, 0.5, 1.0] {
            let mut config = cfg(valid_value());
            config.phases.as_mut().expect("phases")[0]
                .common
                .failed_request_threshold = Some(threshold);
            validate(&config).expect("inclusive unit-interval thresholds are valid");
        }
    }

    #[test]
    fn model_weights_require_the_per_item_unit_interval() {
        for weight in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let mut value = valid_value();
            value["models"] = json!({
                "strategy": "weighted",
                "items": [{"name": "a", "weight": 0.5}, {"name": "b", "weight": 0.5}]
            });
            let mut config = cfg(value);
            config.models.as_mut().expect("models").items[0].weight = Some(weight);
            let error = validate(&config).expect_err("invalid per-item weight must be refused");
            assert!(
                error.to_string().contains("models.items[0].weight"),
                "{error}"
            );
            assert!(error.to_string().contains("[0.0, 1.0]"), "{error}");
        }
    }

    #[test]
    fn control_hooks_admit_http_and_grpc_at_shared_validation() {
        for transport in [None, Some(json!({"type": "http"}))] {
            for hook in ["reset_kv_cache", "server_profiler"] {
                let mut value = valid_value();
                if let Some(transport) = &transport {
                    value["transport"] = transport.clone();
                }
                value["endpoint"]["urls"] =
                    json!(["http://user:secret@localhost:8000/v1?trace=ok"]);
                value["endpoint"][hook] = json!({});
                validate(&cfg(value))
                    .expect("HTTP inference-origin hooks retain URL authentication");
            }
        }
        for scheme in ["grpc", "grpcs"] {
            for control_scheme in ["http", "https"] {
                let mut value = valid_value();
                value["transport"] = json!({"type": "grpc"});
                value["endpoint"]["urls"] = json!([format!("{scheme}://localhost:50051")]);
                value["endpoint"]["server_profiler"] = json!({
                    "urls": [format!("{control_scheme}://localhost:8000/profile?trace=ok")]
                });
                validate(&cfg(value))
                    .expect("gRPC inference with explicit HTTP profiler is supported");
            }
        }
    }

    #[test]
    fn control_hooks_refuse_other_transports_at_shared_validation() {
        for transport in [
            json!({"type": "dry_run"}),
            json!({"type": "websocket"}),
            json!({"type": "sagemaker"}),
            json!({"type": "plugin", "id": "vendor_transport"}),
        ] {
            let mut without_hooks = valid_value();
            without_hooks["transport"] = transport.clone();
            validate(&cfg(without_hooks.clone())).expect("hook-free transports are unaffected");
            for hook in ["reset_kv_cache", "server_profiler"] {
                let mut value = without_hooks.clone();
                value["endpoint"][hook] = json!({});
                // A profiler override does not make unsupported inference transports eligible.
                if hook == "server_profiler" {
                    value["endpoint"][hook]["urls"] = json!(["http://localhost:8000"]);
                }
                let error = validate(&cfg(value)).expect_err("unsupported control-hook transport");
                assert!(
                    error.to_string().contains("require HTTP or gRPC transport"),
                    "{error}"
                );
                assert!(
                    error
                        .to_string()
                        .contains(transport["type"].as_str().unwrap()),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn control_hooks_reject_non_http_origins_before_preparation() {
        for scheme in ["grpc", "grpcs", "ws", "wss"] {
            for hook in ["reset_kv_cache", "server_profiler"] {
                let mut value = valid_value();
                value["transport"] = json!({"type": "grpc"});
                value["endpoint"]["urls"] =
                    json!([format!("{scheme}://user:secret@localhost:50051")]);
                validate(&cfg(value.clone())).expect("hook-free inference origins are unaffected");
                value["endpoint"][hook] = json!({});
                let error = validate(&cfg(value)).expect_err("inferred control origin is not HTTP");
                let diagnostic = error.to_string();
                assert!(
                    diagnostic.contains(hook) && diagnostic.contains("http:// or https://"),
                    "{error}"
                );
                assert!(!diagnostic.contains("secret"), "{error}");
            }
        }
        for urls in [
            json!([]),
            json!(["grpc://localhost:50051"]),
            json!(["http://user:secret@localhost:8000"]),
        ] {
            let mut value = valid_value();
            value["transport"] = json!({"type": "grpc"});
            value["endpoint"]["urls"] = json!(["grpc://localhost:50051"]);
            value["endpoint"]["server_profiler"] = json!({"urls": urls});
            let error = validate(&cfg(value)).expect_err("profiler override must be valid HTTP(S)");
            assert!(error.to_string().contains("serverProfiler.urls"), "{error}");
            assert!(!error.to_string().contains("secret"), "{error}");
        }
        let mut value = valid_value();
        value["transport"] = json!({"type": "grpc"});
        value["endpoint"]["urls"] = json!(["grpc://localhost:50051"]);
        value["endpoint"]["server_profiler"] = json!({"urls": ["http://localhost:8000"]});
        value["endpoint"]["reset_kv_cache"] = json!({});
        let error =
            validate(&cfg(value)).expect_err("profiler override does not redirect cache reset");
        assert!(error.to_string().contains("reset_kv_cache"), "{error}");
    }

    #[test]
    fn config_v2_parity_workers_min_cannot_exceed_workers() {
        let mut config = cfg(valid_value());
        config.runtime = Some(super::super::model::runtime::Runtime {
            workers: Some(4),
            workers_min: Some(8),
            ..Default::default()
        });
        let error = validate(&config).expect_err("minimum cannot override authored maximum");
        assert!(
            error.to_string().contains("workers_min must be <= workers"),
            "{error}"
        );
        for (workers, workers_min) in [
            (Some(4), Some(4)),
            (Some(4), Some(2)),
            (None, Some(8)),
            (Some(4), None),
        ] {
            let runtime = config.runtime.as_mut().unwrap();
            runtime.workers = workers;
            runtime.workers_min = workers_min;
            validate(&config).unwrap();
        }
    }

    /// A `runtime.worker_groups` above the supported topology policy must be
    /// refused at this shared validation seam rather than silently clamped by
    /// `worker_group_count_for_run` into a smaller topology than the one
    /// authored. `aiperf slurm generate` already refuses the same counts, so
    /// both surfaces name the same bound and the same remedy.
    #[test]
    fn worker_groups_above_the_supported_topology_is_refused() {
        let bound = super::super::model::MAX_WORKER_GROUPS;
        let with_worker_groups = |worker_groups: u32| {
            let mut config = cfg(valid_value());
            config.runtime = Some(super::super::model::runtime::Runtime {
                worker_groups,
                ..Default::default()
            });
            config
        };
        // The whole supported range is accepted, including both ends.
        for accepted in [1, 2, bound - 1, bound] {
            validate(&with_worker_groups(accepted)).unwrap_or_else(|error| {
                panic!("worker_groups {accepted} must be accepted: {error}")
            });
        }
        // Above the supported bound: the clamp would shrink it, so refuse instead.
        let error = validate(&with_worker_groups(bound + 1))
            .expect_err("a count above the supported topology must be refused");
        let text = error.to_string();
        assert!(text.contains("runtime.worker_groups"), "{text}");
        assert!(text.contains(&format!("<= {bound}")), "{text}");
        assert!(text.contains(&format!("got {}", bound + 1)), "{text}");
        // Zero is not an "auto" spelling: 1 is the single-process path, and the
        // clamp would otherwise turn 0 into 1 silently.
        let error = validate(&with_worker_groups(0)).expect_err("zero must be refused");
        let text = error.to_string();
        assert!(text.contains("runtime.worker_groups"), "{text}");
        assert!(text.contains(">= 1"), "{text}");
    }

    #[test]
    fn config_v2_parity_cancellation_bounds() {
        for policy in [
            json!({"rate": 150, "delay": -1}),
            json!({"rate": -1, "delay": 0}),
            json!({"rate": 5, "delay": -1}),
        ] {
            let mut value = valid_value();
            value["phases"][0]["cancellation"] = policy;
            let error = validate(&cfg(value)).expect_err("invalid cancellation must fail");
            assert!(error.to_string().contains("cancellation."), "{error}");
        }
        for rate in [0, 5, 100] {
            let mut value = valid_value();
            value["phases"][0]["cancellation"] = json!({"rate": rate, "delay": 0.0});
            let config = cfg(value);
            assert_eq!(
                config.phases.as_ref().unwrap()[0]
                    .common
                    .cancellation
                    .as_ref()
                    .unwrap()
                    .delay,
                0.0
            );
            validate(&config).unwrap();
        }
    }

    #[test]
    fn config_v2_parity_network_latency_bounds_apply_when_disabled() {
        for (field, invalid) in [
            ("ping_interval", 0.0),
            ("ping_interval", -1.0),
            ("mean_ms", -1.0),
        ] {
            let mut value = valid_value();
            value["network_latency"] =
                json!({"enabled": false, "mean_ms": null, "ping_interval": 1.0});
            value["network_latency"][field] = json!(invalid);
            let error = validate(&cfg(value)).expect_err("invalid network latency must fail");
            assert!(
                error
                    .to_string()
                    .contains(&format!("network_latency.{field}")),
                "{error}"
            );
        }
        let mut value = valid_value();
        value["network_latency"] = json!({"enabled": true, "mean_ms": 0.0, "ping_interval": 0.1});
        validate(&cfg(value)).unwrap();
    }

    #[test]
    fn config_v2_parity_phase_counts_reject_zero() {
        for field in [
            "requests",
            "sessions",
            "concurrency",
            "prefill_concurrency",
            "users",
        ] {
            let mut value = valid_value();
            if field == "users" {
                value["phases"][0]["type"] = json!("user_centric");
                value["phases"][0]["rate"] = json!(1.0);
            }
            value["phases"][0][field] = json!(0);
            let error = validate(&cfg(value)).expect_err("zero phase count must fail");
            assert!(
                error.to_string().contains(&format!("{field} must be >= 1")),
                "{error}"
            );
        }
        let mut value = valid_value();
        value["phases"][0]["requests"] = json!(0);
        value["phases"][0]["concurrency"] = json!(0);
        assert!(validate(&cfg(value)).is_err());
    }

    #[test]
    fn unknown_replay_engine_is_rejected_for_each_workload_format() {
        for format in [None, Some("weka_trace"), Some("dag_jsonl")] {
            let mut value = valid_value();
            if let Some(format) = format {
                value["datasets"] = json!([{
                    "sampling": "sequential",
                    "options": {},
                    "type": "file",
                    "format": format,
                    "path": "/not/opened"
                }]);
            }
            value["replay_engine"] = json!("bogus");
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(error.contains("unknown replay engine"), "{error}");
        }
    }

    #[test]
    fn valid_config_passes() {
        assert!(validate(&cfg(valid_value())).is_ok());
    }

    #[test]
    fn tokenizer_server_url_credentials_fail_config_validation_without_echoing() {
        for (raw, secret) in [
            ("https://user:url-password@example.test", "url-password"),
            ("https://example.test?api_key=query-secret", "query-secret"),
        ] {
            let mut value = valid_value();
            value["tokenizer"] = json!({
                "revision": "main",
                "trust_remote_code": false,
                "apply_chat_template": false,
                "server_url": raw,
            });
            let error = validate(&cfg(value)).expect_err("credentials must be refused");
            assert!(!error.to_string().contains(secret), "{error}");
        }
    }

    /// Fixed-schedule replay admits every turn through the phase's prefill cap,
    /// as the oracle's `CreditIssuer.issue_credit` does, so the combination is
    /// valid.
    #[test]
    fn fixed_schedule_accepts_prefill_concurrency() {
        let mut value = valid_value();
        value["phases"][0] = json!({"auto_offset": true,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule",
            "prefill_concurrency": 2
        });
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file",
            "format": "sagemaker_data_capture",
            "path": "/trace.jsonl"
        }]);
        validate(&cfg(value)).expect("prefill_concurrency on fixed_schedule is admitted");
    }

    #[test]
    fn fixed_schedule_without_prefill_concurrency_passes() {
        let mut value = valid_value();
        value["phases"][0] = json!({"auto_offset": true,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule"
        });
        // `fixed_schedule` requires verifiable timing data at
        // resolution; an implicit-timing trace format satisfies that gate
        // without filesystem I/O, keeping this fixture pinned to admission.
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file",
            "format": "sagemaker_data_capture",
            "path": "/trace.jsonl"
        }]);
        validate(&cfg(value)).expect("plain fixed_schedule phase is valid");
    }

    /// A minimal graph-format dataset value whose format carries implicit
    /// timing, so the `fixed_schedule` timing gate passes without filesystem
    /// I/O.
    fn graph_trace_dataset_value() -> serde_json::Value {
        json!([{"sampling": "sequential", "options": {},
            "type": "file",
            "format": "weka_trace",
            "path": "/trace.jsonl"
        }])
    }

    /// The graph arm refuses `fixed_schedule` trace-window offsets in
    /// `validate_graph_phases` (execution only). `config validate` must refuse
    /// them too, or it blesses a run `profile` then kills after preparation.
    #[test]
    fn graph_fixed_schedule_refuses_trace_window_offsets() {
        let mut value = valid_value();
        value["datasets"] = graph_trace_dataset_value();
        value["phases"][0] = json!({"auto_offset": false,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule",
            "start_offset": 5
        });
        let error = validate(&cfg(value)).expect_err("graph fixed_schedule refuses start_offset");
        assert!(
            error.to_string().contains("start_offset/end_offset"),
            "{error}"
        );

        let mut value = valid_value();
        value["datasets"] = graph_trace_dataset_value();
        value["phases"][0] = json!({"auto_offset": false,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule",
            "end_offset": 5
        });
        let error = validate(&cfg(value)).expect_err("graph fixed_schedule refuses end_offset");
        assert!(
            error.to_string().contains("start_offset/end_offset"),
            "{error}"
        );
    }

    /// The graph arm refuses ramps on a `fixed_schedule` phase in
    /// `validate_graph_phases`; `config validate` must refuse them too.
    #[test]
    fn graph_fixed_schedule_refuses_ramps() {
        for ramp in ["concurrency_ramp", "prefill_ramp", "rate_ramp"] {
            let mut value = valid_value();
            value["datasets"] = graph_trace_dataset_value();
            let mut phase = json!({"auto_offset": true,
                "name": "profiling",
                "kind": "profiling",
                "exclude_from_results": false,
                "seamless": false,
                "type": "fixed_schedule"
            });
            phase[ramp] = json!({"duration": 5.0, "strategy": "linear"});
            value["phases"][0] = phase;
            let error = validate(&cfg(value)).expect_err(ramp);
            assert!(
                error.to_string().contains("do not accept ramps"),
                "{ramp}: {error}"
            );
        }
    }

    /// A non-graph `fixed_schedule` run keeps accepting the trace-window
    /// offsets: only the graph arm cannot honor them, so the rule must not
    /// become a false refusal for the scheduled path.
    #[test]
    fn fixed_schedule_offsets_stay_admitted_on_a_scheduled_run() {
        let mut value = valid_value();
        value["phases"][0] = json!({"auto_offset": false,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule",
            "start_offset": 5
        });
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file",
            "format": "sagemaker_data_capture",
            "path": "/trace.jsonl"
        }]);
        validate(&cfg(value)).expect("a scheduled fixed_schedule run admits trace-window offsets");
    }

    /// A gRPC fixture: the transport is gRPC and the endpoint URL uses the
    /// `grpc://` scheme the native transport registers.
    fn grpc_value() -> serde_json::Value {
        let mut value = valid_value();
        value["transport"] = json!({"type": "grpc"});
        value["endpoint"]["urls"] = json!(["grpc://localhost:50051"]);
        value
    }

    #[test]
    fn read_idle_bound_is_refused_by_name_on_grpc() {
        // The gRPC client has no per-message idle timer, so an authored
        // non-default bound would be accepted and silently ignored. It must be
        // refused by name, naming both the field and the transport.
        let mut value = grpc_value();
        value["endpoint"]["read_idle_timeout"] = json!(1.0);
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(error.contains("readIdleTimeout"), "{error}");
        assert!(error.contains("gRPC"), "{error}");
        assert!(error.contains("HTTP transports"), "{error}");
    }

    #[test]
    fn read_idle_bound_default_and_zero_are_handled_on_grpc() {
        // The disabled default is not a user request, so it is simply not applied.
        assert!(validate(&cfg(grpc_value())).is_ok());
        // A direct resolved run cannot distinguish a zero value from unset;
        // the canonical authoring layer rejects an explicit default earlier.
        let mut value = grpc_value();
        value["endpoint"]["read_idle_timeout"] = json!(0.0);
        assert!(validate(&cfg(value)).is_ok());
        // A positive resolved value is refused, preserving the HTTP-only option scope.
        let mut value = grpc_value();
        value["endpoint"]["read_idle_timeout"] = json!(300.0);
        assert!(validate(&cfg(value)).is_err());
    }

    #[test]
    fn read_idle_bound_is_refused_by_name_on_websocket() {
        let websocket = |bound: f64| {
            let mut value = valid_value();
            value["transport"] = json!({"type": "websocket"});
            value["endpoint"]["urls"] = json!(["ws://localhost:8000"]);
            value["endpoint"]["read_idle_timeout"] = json!(bound);
            value
        };
        // `0` is the disabled default, which a direct resolved run cannot tell
        // apart from unset; the canonical authoring layer refuses an explicit
        // `0` earlier (`authored_read_idle_default_is_refused_on_non_http_transports`).
        assert!(validate(&cfg(websocket(0.0))).is_ok());
        for bound in [1.0, 300.0] {
            let error = validate(&cfg(websocket(bound))).unwrap_err().to_string();
            assert!(error.contains("readIdleTimeout"), "{error}");
            assert!(error.contains("WebSocket"), "{error}");
            assert!(error.contains("stream_idle_timeout_seconds"), "{error}");
        }
    }

    #[test]
    fn read_idle_bound_is_accepted_on_http() {
        // The rule is scoped to gRPC: every HTTP transport keeps the bound.
        let mut value = valid_value();
        value["endpoint"]["read_idle_timeout"] = json!(1.0);
        assert!(validate(&cfg(value)).is_ok());
        let mut value = valid_value();
        value["transport"] = json!({"type": "http"});
        value["endpoint"]["read_idle_timeout"] = json!(1.0);
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn read_idle_bound_does_not_extend_or_constrain_the_total_budget() {
        for (total, idle) in [(1.0, 300.0), (21_600.0, 100_000.0), (0.0, 1.0)] {
            let mut value = valid_value();
            value["endpoint"]["timeout_seconds"] = json!(total);
            value["endpoint"]["read_idle_timeout"] = json!(idle);
            assert!(validate(&cfg(value)).is_ok());
        }
    }

    /// The valid fixture with complete SigV4 signing intent on its endpoint.
    fn sigv4_value() -> serde_json::Value {
        let mut value = valid_value();
        value["endpoint"]["auth_type"] = json!("sigv4");
        value["endpoint"]["aws_region"] = json!("us-east-1");
        value["endpoint"]["aws_service"] = json!("sagemaker");
        value
    }

    #[test]
    fn sigv4_intent_with_full_scope_passes() {
        assert!(validate(&cfg(sigv4_value())).is_ok());
        // aws_profile is optional signing intent.
        let mut value = sigv4_value();
        value["endpoint"]["aws_profile"] = json!("bench");
        assert!(validate(&cfg(value)).is_ok());
        // An explicit HTTP transport selection is accepted.
        let mut value = sigv4_value();
        value["transport"] = json!({"type": "http"});
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn aws_options_without_sigv4_are_rejected() {
        for (field, field_value) in [
            ("aws_region", json!("us-east-1")),
            ("aws_profile", json!("bench")),
            ("aws_service", json!("sagemaker")),
        ] {
            let mut value = valid_value();
            value["endpoint"][field] = field_value;
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(error.contains(field), "{error}");
            assert!(error.contains("auth_type"), "{error}");
        }
        let mut value = valid_value();
        value["endpoint"]["aws_region"] = json!("us-east-1");
        value["endpoint"]["aws_service"] = json!("sagemaker");
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(error.contains("aws_region, aws_service"), "{error}");
    }

    #[test]
    fn sigv4_requires_region_and_service() {
        let mut value = valid_value();
        value["endpoint"]["auth_type"] = json!("sigv4");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("endpoint.aws_region is required"), "{error}");

        value["endpoint"]["aws_region"] = json!("us-east-1");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("endpoint.aws_service is required"),
            "{error}"
        );

        value["endpoint"]["aws_service"] = json!("sagemaker");
        assert!(validate(&cfg(value)).is_ok());

        // Blank scope components count as absent.
        let mut value = sigv4_value();
        value["endpoint"]["aws_region"] = json!("  ");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("endpoint.aws_region is required"), "{error}");
        value["endpoint"]["aws_region"] = json!("us-east-1");
        value["endpoint"]["aws_service"] = json!("");
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(
            error.contains("endpoint.aws_service is required"),
            "{error}"
        );
    }

    /// Any legal signing name is a valid credential scope: the oracle's
    /// `_validate_sigv4_auth` (ai-dynamo/aiperf @ 0787354a) rejects only a
    /// missing one, so Bedrock and API Gateway endpoints validate. The signing
    /// name for Bedrock is `bedrock`; `bedrock-runtime` is an API id, not a
    /// credential scope, so it is deliberately not taught here.
    #[test]
    fn sigv4_accepts_any_signing_service() {
        for service in ["sagemaker", "bedrock", "execute-api"] {
            let mut value = sigv4_value();
            value["endpoint"]["aws_service"] = json!(service);
            validate(&cfg(value)).unwrap_or_else(|error| {
                panic!("endpoint.aws_service {service:?} must be accepted: {error}")
            });
        }
    }

    #[test]
    fn sigv4_rejects_a_malformed_signing_name() {
        for service in ["Bedrock", " bedrock", "bedrock/x", "bedrock_runtime"] {
            let mut value = sigv4_value();
            value["endpoint"]["aws_service"] = json!(service);
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(
                error.contains("is not a valid AWS signing name"),
                "endpoint.aws_service {service:?} must be refused: {error}"
            );
        }
    }

    #[test]
    fn sagemaker_transport_rejects_a_conflicting_signing_name() {
        let mut value = sigv4_value();
        value["transport"] = json!({"type": "sagemaker"});
        value["endpoint"]["aws_service"] = json!("bedrock");
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(
            error.contains("conflicts with the sagemaker transport"),
            "{error}"
        );

        // Omitted, blank, and explicit "sagemaker" all agree with the
        // transport's derived scope.
        for service in [None, Some(""), Some("sagemaker")] {
            let mut value = sigv4_value();
            value["transport"] = json!({"type": "sagemaker"});
            match service {
                Some(service) => value["endpoint"]["aws_service"] = json!(service),
                None => {
                    value["endpoint"]
                        .as_object_mut()
                        .expect("endpoint object")
                        .remove("aws_service");
                }
            }
            validate(&cfg(value)).unwrap_or_else(|error| {
                panic!("aws_service {service:?} must be accepted: {error}")
            });
        }
    }

    #[test]
    fn sigv4_requires_a_signing_transport() {
        for transport in [
            json!({"type": "grpc"}),
            json!({"type": "websocket"}),
            json!({"type": "dry_run"}),
        ] {
            let mut value = sigv4_value();
            value["transport"] = transport;
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(
                error.contains("requires a transport that signs requests"),
                "{error}"
            );
        }
    }

    /// Captures WARN events' `message` fields for the api-key/auth-type
    /// warning assertions (the subscriber shape mirrors the one in
    /// `crate::endpoints::anthropic`'s tests).
    #[derive(Default)]
    struct WarningMessages(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl tracing::Subscriber for WarningMessages {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.level() == &tracing::Level::WARN
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Message(Option<String>);

            impl tracing::field::Visit for Message {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }

            let mut message = Message(None);
            event.record(&mut message);
            if let Some(message) = message.0 {
                self.0.lock().unwrap().push(message);
            }
        }

        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// Oracle text, probed at ai-dynamo/aiperf 0787354a on Python 3.13.12
    /// (`RequestSignerType.SIGV4` renders as `sigv4` through the f-string).
    const API_KEY_SIGV4_WARNING: &str = "--api-key is ignored when --auth-type sigv4 is set: \
        request signing replaces API-key auth, so the key is not sent. \
        Drop --api-key to silence this warning.";

    #[test]
    fn api_key_with_sigv4_warns_but_validates() {
        let warnings = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut value = sigv4_value();
        value["endpoint"]["api_key"] = json!("sk-authored-key");
        let cfg = cfg(value);
        // Validation itself stays silent (it runs several times per run); the
        // warning is the parent CLI's once-per-process call.
        validate(&cfg).expect("api_key with sigv4 warns, not errors");
        tracing::subscriber::with_default(
            WarningMessages(std::sync::Arc::clone(&warnings)),
            || {
                warn_api_key_ignored_with_signing(&cfg);
            },
        );
        let warnings = warnings.lock().unwrap();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].contains(API_KEY_SIGV4_WARNING),
            "{}",
            warnings[0]
        );
    }

    #[test]
    fn api_key_warning_skips_absent_and_redacted_keys() {
        for api_key in [None, Some("<redacted>")] {
            let warnings = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut value = sigv4_value();
            if let Some(api_key) = api_key {
                value["endpoint"]["api_key"] = json!(api_key);
            }
            let cfg = cfg(value);
            validate(&cfg).expect("fixture is valid");
            tracing::subscriber::with_default(
                WarningMessages(std::sync::Arc::clone(&warnings)),
                || {
                    warn_api_key_ignored_with_signing(&cfg);
                },
            );
            assert!(warnings.lock().unwrap().is_empty());
        }
        // An authored key without signing intent is bearer auth: no warning.
        let warnings = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut value = valid_value();
        value["endpoint"]["api_key"] = json!("sk-authored-key");
        let cfg = cfg(value);
        validate(&cfg).expect("plain bearer config is valid");
        tracing::subscriber::with_default(
            WarningMessages(std::sync::Arc::clone(&warnings)),
            || {
                warn_api_key_ignored_with_signing(&cfg);
            },
        );
        assert!(warnings.lock().unwrap().is_empty());
    }

    #[test]
    fn validate_itself_no_longer_emits_the_api_key_warning() {
        // The parent CLI owns the once-per-process emission; shared
        // `validate()` must stay silent so the run prints it exactly once.
        let warnings = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut value = sigv4_value();
        value["endpoint"]["api_key"] = json!("sk-authored-key");
        let cfg = cfg(value);
        tracing::subscriber::with_default(
            WarningMessages(std::sync::Arc::clone(&warnings)),
            || {
                validate(&cfg).expect("api_key with sigv4 validates");
            },
        );
        assert!(warnings.lock().unwrap().is_empty());
    }

    #[test]
    fn inactive_allow_empty_content_warns_only_when_chat_streaming_cannot_use_it() {
        for (streaming, authored_type, canonical_type, expected_warning) in [
            (true, "chat", "chat", None),
            (
                false,
                "chat",
                "chat",
                Some(
                    "--allow-empty-content has no effect unless --streaming is set with endpoint \
                     type 'chat' (got streaming=False, type 'chat'). Drop --allow-empty-content \
                     to silence this warning.",
                ),
            ),
            (
                true,
                "completions",
                "completions",
                Some(
                    "--allow-empty-content has no effect unless --streaming is set with endpoint \
                     type 'chat' (got streaming=True, type 'completions'). Drop \
                     --allow-empty-content to silence this warning.",
                ),
            ),
            (
                false,
                "Chat",
                "chat",
                Some(
                    "--allow-empty-content has no effect unless --streaming is set with endpoint \
                     type 'chat' (got streaming=False, type 'chat'). Drop --allow-empty-content \
                     to silence this warning.",
                ),
            ),
            (
                true,
                "COMPLETIONS",
                "completions",
                Some(
                    "--allow-empty-content has no effect unless --streaming is set with endpoint \
                     type 'chat' (got streaming=True, type 'completions'). Drop \
                     --allow-empty-content to silence this warning.",
                ),
            ),
            (true, "Chat", "chat", None),
            (true, "chat_completions", "chat", None),
        ] {
            let warnings = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut value = valid_value();
            value["endpoint"]["streaming"] = json!(streaming);
            value["endpoint"]["type"] = json!(authored_type);
            value["endpoint"]["allow_empty_content"] = json!(true);
            let cfg = cfg(value);
            validate(&cfg).expect("inactive empty-content setting warns, not errors");
            tracing::subscriber::with_default(
                WarningMessages(std::sync::Arc::clone(&warnings)),
                || warn_inactive_allow_empty_content(&cfg, canonical_type),
            );
            let warnings = warnings.lock().unwrap();
            match expected_warning {
                Some(expected) => {
                    assert_eq!(warnings.len(), 1, "{warnings:?}");
                    assert_eq!(warnings[0], expected);
                }
                None => assert!(warnings.is_empty(), "{warnings:?}"),
            }
        }
    }

    #[test]
    fn runtime_stats_interval_rejects_invalid_direct_wire_values() {
        let mut value = cfg(valid_value());
        let mut runtime = crate::config::model::runtime::Runtime::default();
        for seconds in [-0.1, 1000.1, f64::INFINITY, f64::NAN] {
            runtime.stats_interval = Some(seconds);
            value.runtime = Some(runtime.clone());
            let error = validate(&value).expect_err("invalid interval must fail");
            assert!(error.to_string().contains("runtime.stats_interval"));
        }
        runtime.stats_interval = Some(0.0);
        value.runtime = Some(runtime);
        assert!(validate(&value).is_ok());
    }

    #[test]
    fn runtime_api_bind_rejects_port_zero_and_host_without_port() {
        let mut value = cfg(valid_value());
        let mut runtime = crate::config::model::runtime::Runtime {
            api_port: Some(0),
            ..Default::default()
        };
        value.runtime = Some(runtime.clone());
        let error = validate(&value).expect_err("port 0 must fail");
        assert!(error.to_string().contains("runtime.api_port"), "{error}");

        runtime.api_port = None;
        runtime.api_host = Some("0.0.0.0".to_owned());
        value.runtime = Some(runtime.clone());
        let error = validate(&value).expect_err("host without a port must fail");
        assert!(
            error
                .to_string()
                .contains("api_host requires api_port to be set"),
            "{error}"
        );

        // An effective port — explicit CLI, authored config, or the
        // environment, all resolved into `runtime.api_port` before validation —
        // satisfies the host requirement. Bounds are inclusive.
        for port in [1_u16, 8080, 65535] {
            runtime.api_port = Some(port);
            value.runtime = Some(runtime.clone());
            assert!(validate(&value).is_ok(), "port {port} must be accepted");
        }
    }

    #[test]
    fn dataset_block_size_and_entries_require_positive_values() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential",
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "options": {"block_size": 0}, "entries": 1
        }]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("dataset.options.block_size"), "{error}");

        value["datasets"][0]["options"]["block_size"] = json!(16);
        assert!(validate(&cfg(value.clone())).is_ok());
        value["datasets"][0]["entries"] = json!(0);
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(error.contains("dataset.entries"), "{error}");

        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "sharegpt", "format": "single_turn",
            "source": {"type": "hugging_face", "dataset": "sharegpt"}, "entries": 0
        }]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("dataset.entries"), "{error}");
        value["datasets"][0]["entries"] = json!(1);
        assert!(validate(&cfg(value)).is_ok());

        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic", "prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm", "block_size": 0}
        }]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("dataset.prompts.block_size"), "{error}");
        value["datasets"][0]["prompts"]["block_size"] = json!(1);
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn video_audio_channels_and_codec_are_checked_before_preparation() {
        for (channels, codec, accepted) in [
            (0, None, true),
            (2, None, true),
            (3, None, false),
            (0, Some("libopus"), false),
            (1, Some("libopus"), true),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([{
                "type": "synthetic", "sampling": "sequential", "turn_delay_ratio": 1.0,
                "prompts": {"batch_size": 1, "isl": {"mean": 10.0, "stddev": 0.0},
                    "random_corpus_style": "vllm"},
                "video": {"audio": {"channels": channels, "codec": codec,
                    "depth": 16, "sample_rate": 44.1}, "batch_size": 1,
                    "codec": "libvpx-vp9", "duration": 1.0, "format": "webm",
                    "fps": 1, "synth_type": "noise"}
            }]);
            let result = validate(&cfg(value));
            assert_eq!(
                result.is_ok(),
                accepted,
                "channels={channels}, codec={codec:?}"
            );
            if let Err(error) = result {
                assert!(error.to_string().contains("dataset.video.audio"), "{error}");
            }
        }
    }

    // ---- validate_file_dataset_source ---------------------------------------

    /// Oracle `_validate_source_xor` (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn file_dataset_requires_exactly_one_source() {
        for dataset in [
            json!({"sampling": "sequential", "options": {}, "type": "file",
                "path": "/tmp/trace.jsonl", "records": [{"text": "hello"}]}),
            json!({"sampling": "sequential", "options": {}, "type": "file"}),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([dataset]);
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(
                error.contains("dataset requires exactly one source"),
                "{error}"
            );
        }
        for dataset in [
            json!({"sampling": "sequential", "options": {}, "type": "file", "path": "/tmp/trace.jsonl"}),
            json!({"sampling": "sequential", "options": {}, "type": "file", "records": [{"text": "hello"}]}),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([dataset]);
            validate(&cfg(value))
                .unwrap_or_else(|error| panic!("single source must pass: {error}"));
        }
    }

    #[test]
    fn file_records_dict_requires_random_pool_format() {
        // An explicit non-random_pool format rejects a pools map.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file",
            "format": "mooncake_trace", "records": {"pool_a": [{"text": "hello"}]}}]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("dict-of-lists (multi-pool) is only valid for format: random_pool"),
            "{error}"
        );
        // Explicit random_pool admits it; an unset format cannot auto-detect
        // a pools map, so it is rejected like the oracle's single_turn default.
        value["datasets"][0]["format"] = json!("random_pool");
        validate(&cfg(value.clone())).expect("random_pool admits a pools map");
        value["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("format");
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(
            error.contains("dict-of-lists (multi-pool) is only valid for format: random_pool"),
            "{error}"
        );
    }

    /// The native object-document formats take `records` as one JSON object;
    /// the oracle's multi-pool restriction has no counterpart for them
    /// (native-only formats — absent from the oracle's loader registry, pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn file_object_document_records_accepted_for_native_document_formats() {
        for (format, records) in [
            ("otel_genai", json!({"resourceSpans": [{"scopeSpans": []}]})),
            (
                "aiperf_trace",
                json!({"schema": "aiperf.trace.v1", "session_id": 1, "block_size": 16,
                    "segments": [], "inference_calls": []}),
            ),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([{"sampling": "sequential", "options": {},
                "type": "file", "format": format, "records": records}]);
            validate(&cfg(value))
                .unwrap_or_else(|error| panic!("object document must pass for {format}: {error}"));
        }
    }

    /// Only the oracle's `X | None` synthesis members tolerate an explicit
    /// null; the non-nullable multipliers/booleans reject it, and a null
    /// `max_context_length` is `None` to the scope rule.
    #[test]
    fn synthesis_and_open_loop_nullability_follows_the_oracle() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace"}]);
        for (key, fragment) in [
            ("speedup_ratio", "must be a finite number greater than 0"),
            (
                "output_len_multiplier",
                "must be a finite number greater than or equal to 0",
            ),
            ("prefix_root_multiplier", "must be an integer at least 1"),
            ("use_think_time_only", "must be a boolean"),
        ] {
            value["datasets"][0]["synthesis"] = json!({key: null});
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains(&format!("dataset.synthesis.{key} {fragment}")),
                "{key}: {error}"
            );
        }
        // Nullable members read an explicit null as absent; a null
        // max_context_length also stays outside the Weka-scope check.
        value["datasets"][0]["synthesis"] = json!({"max_isl": null, "max_osl": null, "max_context_length": null, "allow_dataset_wrap": null});
        validate(&cfg(value.clone())).expect("nullable nulls must read as absent");
        for wrap in [false, true] {
            value["datasets"][0]["synthesis"] = json!({"allow_dataset_wrap": wrap});
            validate(&cfg(value.clone())).expect("explicit wrap booleans remain valid");
        }
        value["datasets"][0]["synthesis"] = json!({"allow_dataset_wrap": "false"});
        assert!(
            validate(&cfg(value.clone()))
                .unwrap_err()
                .to_string()
                .contains("must be a boolean")
        );

        // The open-loop flags are non-nullable booleans.
        value["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("synthesis");
        for key in ["open_loop_replay", "open_loop_strict"] {
            value["datasets"][0]["options"] = json!({key: null});
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains(&format!("dataset.options.{key} must be a boolean")),
                "{key}: {error}"
            );
        }
    }

    // ---- validate_dataset_replay_options ------------------------------------

    /// Oracle `Field(gt=0.0, le=1.0)` / `gt=0.0` ratio and cap bounds
    /// (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn replay_ratio_and_cap_options_require_oracle_bounds() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "baseten_trace"}]);
        for bad in [json!(0.0), json!(-0.5), json!(1.5), json!("0.5")] {
            value["datasets"][0]["options"]["trace_session_sample_ratio"] = bad;
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains(
                    "dataset.options.trace_session_sample_ratio must be a finite number in (0, 1]"
                ),
                "{error}"
            );
        }
        for good in [json!(0.5), json!(1.0)] {
            value["datasets"][0]["options"]["trace_session_sample_ratio"] = good;
            validate(&cfg(value.clone())).expect("(0, 1] ratio must pass");
        }
        // An explicit null reads as absent only for the oracle's `X | None`
        // fields (every options-bag knob here is nullable); the synthesis
        // multipliers are non-nullable.
        value["datasets"][0]["options"]["trace_session_sample_ratio"] = serde_json::Value::Null;
        value["datasets"][0]["options"]["max_idle_gap_cap_seconds"] = serde_json::Value::Null;
        value["datasets"][0]["options"]["text_batch_size"] = serde_json::Value::Null;
        value["datasets"][0]["synthesis"] = json!({"max_isl": null, "idle_gap_cap_seconds": null});
        validate(&cfg(value.clone())).expect("nullable explicit nulls must read as absent");
        value["datasets"][0]["synthesis"] = json!({"speedup_ratio": null});
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error
                .contains("dataset.synthesis.speedup_ratio must be a finite number greater than 0"),
            "{error}"
        );
        value["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("options");
        value["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("synthesis");

        for (key, bad, good) in [
            ("max_idle_gap_cap_seconds", json!(0.0), json!(30.0)),
            ("replay_speedup", json!(-1.0), json!(10.0)),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([{"sampling": "sequential", "options": {key: bad},
                "type": "file", "path": "/tmp/trace.jsonl", "format": "baseten_trace"}]);
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains(&format!(
                    "dataset.options.{key} must be a finite number greater than 0"
                )),
                "{error}"
            );
            value["datasets"][0]["options"][key] = good;
            validate(&cfg(value)).expect("positive value must pass");
        }

        // The oracle's `ge=0.0` inter-turn cap rule binds corpus-wide; the
        // Weka-specific twin keeps its own diagnostic (weka_replay_options
        // runs first), so exercise a non-Weka format here.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential",
            "options": {"inter_turn_delay_cap_seconds": -1.0},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace"}]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("finite non-negative range"), "{error}");
        value["datasets"][0]["options"]["inter_turn_delay_cap_seconds"] = json!(0.0);
        validate(&cfg(value)).expect("zero cap must pass");
    }

    /// Oracle `BasetenTraceDatasetLoader._reject_extra_input_collisions`: loader-injected
    /// per-turn keys refuse a colliding `--extra-inputs` key unless the matching
    /// opt-out is set; `max_tokens` is not guarded.
    #[test]
    fn baseten_trace_rejects_colliding_extra_inputs() {
        let build = |extra: serde_json::Value, options: serde_json::Value| {
            let mut value = valid_value();
            value["endpoint"]["extra"] = extra;
            value["datasets"] = json!([{"sampling": "sequential", "options": options,
                "type": "file", "path": "/tmp/trace.parquet", "format": "baseten_trace"}]);
            cfg(value)
        };
        let error = validate(&build(json!({"min_tokens": 5}), json!({})))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(
                "--extra-inputs min_tokens is overwritten per-turn by the baseten_trace loader; \
                 pass --no-force-min-tokens to send your value instead"
            ),
            "{error}"
        );
        let error = validate(&build(
            json!({"hash_ids": [1], "block_size": 16}),
            json!({}),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("hash_ids is overwritten")
                && error.contains("; --extra-inputs block_size"),
            "{error}"
        );
        assert!(error.contains("--omit-kv-hints"), "{error}");
        validate(&build(
            json!({"min_tokens": 5}),
            json!({"force_min_tokens": false}),
        ))
        .expect("opt-out passes");
        validate(&build(
            json!({"hash_ids": [1], "block_size": 16}),
            json!({"omit_kv_hints": true}),
        ))
        .expect("opt-out passes");
        validate(&build(json!({"max_tokens": 5}), json!({}))).expect("max_tokens is unguarded");
    }

    /// Oracle `_validate_batch_sizes_random_pool_only` and the `Field(ge=0)`
    /// batch-size bounds (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn file_batch_sizes_require_random_pool_and_nonnegative_integers() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {"text_batch_size": 2, "image_batch_size": 0},
            "type": "file", "format": "random_pool", "path": "/tmp/pools"}]);
        validate(&cfg(value.clone())).expect("random_pool batch sizes must pass");

        value["datasets"][0]["format"] = json!("mooncake_trace");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("rejected on formats other than random_pool"),
            "{error}"
        );

        for bad in [json!(-1), json!(1.5), json!("2")] {
            value["datasets"][0]["format"] = json!("random_pool");
            value["datasets"][0]["options"]["image_batch_size"] = bad;
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains("dataset.options.image_batch_size must be a non-negative integer"),
                "{error}"
            );
        }
    }

    /// Oracle `_validate_open_loop_strict_requires_open_loop` (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn open_loop_strict_requires_open_loop_replay() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential",
            "options": {"open_loop_strict": true, "open_loop_replay": false},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "baseten_trace"}]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("dataset.options.open_loop_strict requires open-loop replay"),
            "{error}"
        );
        // Strict alone is fine: open_loop_replay defaults to true.
        value["datasets"][0]["options"] = json!({"open_loop_strict": true});
        validate(&cfg(value.clone())).expect("strict with default open loop must pass");
        value["datasets"][0]["options"] =
            json!({"open_loop_strict": true, "open_loop_replay": true});
        validate(&cfg(value)).expect("strict with explicit open loop must pass");
    }

    // ---- validate_trace_synthesis_bounds ------------------------------------

    /// Oracle `SynthesisConfig` field bounds (pinned ai-dynamo/aiperf @ 62510dc2b) plus the
    /// dataset-level `trace_idle_gap_cap_seconds`/`max_context_length` bounds.
    #[test]
    fn trace_synthesis_fields_require_oracle_bounds() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "synthesis": {"speedup_ratio": 0.0}}]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error
                .contains("dataset.synthesis.speedup_ratio must be a finite number greater than 0"),
            "{error}"
        );

        for (key, bad) in [
            ("prompt_len_multiplier", json!(-2.0)),
            ("prefix_len_multiplier", json!(0.0)),
        ] {
            value["datasets"][0]["synthesis"] = json!({});
            value["datasets"][0]["synthesis"][key] = bad;
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains(&format!(
                    "dataset.synthesis.{key} must be a finite number greater than 0"
                )),
                "{error}"
            );
            value["datasets"][0]["synthesis"][key] = json!(1.5);
            validate(&cfg(value.clone())).expect("positive multiplier must pass");
        }

        value["datasets"][0]["synthesis"] = json!({"output_len_multiplier": -0.5});
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("dataset.synthesis.output_len_multiplier must be a finite number greater than or equal to 0"),
            "{error}"
        );
        value["datasets"][0]["synthesis"] = json!({"output_len_multiplier": 0.0});
        validate(&cfg(value.clone())).expect("zero output multiplier must pass");

        value["datasets"][0]["synthesis"] = json!({"idle_gap_cap_seconds": -1.0});
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("dataset.synthesis.idle_gap_cap_seconds must be a finite number greater than or equal to 0"),
            "{error}"
        );
        value["datasets"][0]["synthesis"] = json!({"idle_gap_cap_seconds": 0.0});
        validate(&cfg(value.clone())).expect("zero idle-gap cap must pass");

        for key in ["prefix_root_multiplier", "max_isl", "max_osl"] {
            value["datasets"][0]["synthesis"] = json!({});
            value["datasets"][0]["synthesis"][key] = json!(0);
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains(&format!(
                    "dataset.synthesis.{key} must be an integer at least 1"
                )),
                "{error}"
            );
            value["datasets"][0]["synthesis"][key] = json!(1);
            validate(&cfg(value.clone())).expect("a positive integer must pass");
        }

        // max_context_length's `ge=1` bound binds ahead of its Weka-scope
        // rule, so exercise it on a scope-legal format.
        value["datasets"][0]["format"] = json!("weka_trace");
        value["datasets"][0]["synthesis"] = json!({"max_context_length": 0});
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("dataset.synthesis.max_context_length must be an integer at least 1"),
            "{error}"
        );
        value["datasets"][0]["synthesis"] = json!({"max_context_length": 8000});
        validate(&cfg(value.clone())).expect("a positive context length must pass");
        value["datasets"][0]["format"] = json!("mooncake_trace");

        // A non-object synthesis block is refused rather than ignored.
        value["datasets"][0]["synthesis"] = json!(["not", "an", "object"]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("dataset.synthesis must be an object"),
            "{error}"
        );

        // The same bounds bind on a public dataset's synthesis mirror.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "semianalysis_cc_traces_weka", "format": "weka_trace",
            "source": {"type": "hugging_face", "dataset": "semianalysisai/cc-traces-weka-062126"},
            "synthesis": {"max_osl": 0}}]);
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(
            error.contains("dataset.synthesis.max_osl must be an integer at least 1"),
            "{error}"
        );
    }

    /// Oracle `_validate_trace_delay_exclusivity` binds on every file/public
    /// dataset regardless of format (pinned ai-dynamo/aiperf @ 62510dc2b); the
    /// Weka-scoped twin reports the same diagnostic for Weka formats.
    #[test]
    fn trace_delay_flags_are_mutually_exclusive_beyond_weka() {
        for dataset in [
            json!({"sampling": "sequential", "options": {}, "type": "file",
                "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
                "synthesis": {"use_think_time_only": true}}),
            json!({"sampling": "sequential", "options": {}, "type": "public",
                "name": "sharegpt", "format": "single_turn",
                "source": {"type": "hugging_face", "dataset": "sharegpt"},
                "synthesis": {"use_think_time_only": true}}),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([dataset]);
            value["ignore_trace_delays"] = json!(true);
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(
                error.contains(
                    "--ignore-trace-delays and --use-think-time-only are mutually exclusive"
                ),
                "{error}"
            );
        }
    }

    // ---- validate_public_dataset_source -------------------------------------

    /// Oracle `_DatasetName` `min_length=1` and `_validate_weka_hf` (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn public_dataset_source_rules() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "", "format": "single_turn",
            "source": {"type": "hugging_face", "dataset": "sharegpt"}}]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("dataset.name must not be empty"), "{error}");

        for source in [
            json!({"type": "hugging_face"}),
            json!({"type": "hugging_face", "dataset": "   "}),
        ] {
            value["datasets"][0]["name"] = json!("weka_hf");
            value["datasets"][0]["format"] = json!("weka_trace");
            value["datasets"][0]["source"] = source;
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert!(
                error.contains("requires a non-empty source.dataset HuggingFace repo"),
                "{error}"
            );
        }
        value["datasets"][0]["source"] = json!({"type": "hugging_face", "dataset": "org/repo"});
        validate(&cfg(value)).expect("weka_hf with a repo must pass");
    }

    /// Oracle `_validate_hf_mooncake` repo requirement and
    /// `validate_hf_mooncake_replay` gates.
    #[test]
    fn mooncake_hf_replay_gates() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "mooncake_hf", "format": "mooncake_hf",
            "source": {"type": "hugging_face", "dataset": "org/trajectories", "split": "test"}}]);
        validate(&cfg(value.clone())).expect("mooncake_hf with a repo and chat endpoint passes");

        value["datasets"][0]["source"] = json!({"type": "hugging_face"});
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains(
                "dataset mooncake_hf (--public-dataset mooncake_hf) requires a non-empty \
                 hf_mooncake_dataset (--hf-mooncake-dataset) HuggingFace repo"
            ),
            "{error}"
        );

        value["datasets"][0]["source"] =
            json!({"type": "hugging_face", "dataset": "org/trajectories"});
        value["endpoint"]["type"] = json!("completions");
        let error = validate_hf_mooncake_replay(&cfg(value.clone())).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mooncake_hf requires --endpoint-type chat"),
            "{error}"
        );

        value["endpoint"]["type"] = json!("chat");
        value["phases"][0] = json!({"auto_offset": true,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule"
        });
        let error = validate_hf_mooncake_replay(&cfg(value.clone())).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mooncake_hf has no recorded timing"),
            "{error}"
        );

        value["phases"][0] = valid_value()["phases"][0].clone();
        value["endpoint"]["extra"] = json!({"messages": "override", "tools": "override"});
        let error = validate_hf_mooncake_replay(&cfg(value)).unwrap_err();
        // The oracle renders `sorted(keys)` as a Python list of single-quoted
        // strings, not a Rust debug list.
        assert!(
            error
                .to_string()
                .contains("mooncake_hf: --extra-inputs must not override ['messages', 'tools']"),
            "{error}"
        );

        // The fixed-schedule gate is a dataset property: it fires even when
        // no endpoint section is authored.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "mooncake_hf", "format": "mooncake_hf",
            "source": {"type": "hugging_face", "dataset": "org/trajectories"}}]);
        value.as_object_mut().unwrap().remove("endpoint");
        value["phases"][0] = json!({"auto_offset": true,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule"
        });
        let error = validate_hf_mooncake_replay(&cfg(value)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mooncake_hf has no recorded timing"),
            "{error}"
        );

        // The gates are a loader property, not a catalog property: a file
        // dataset that selects `format: mooncake_hf` replays the same
        // trajectories and is gated identically.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "format": "mooncake_hf", "path": "/tmp/trajectories.jsonl"}]);
        value["endpoint"]["type"] = json!("completions");
        let error = validate_hf_mooncake_replay(&cfg(value)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("mooncake_hf requires --endpoint-type chat"),
            "{error}"
        );
    }

    // ---- validate_distributions --------------------------------------------

    /// A valid config whose synthetic ISL is the given distribution.
    fn cfg_with_isl(isl: &serde_json::Value) -> BenchmarkConfig {
        let mut v = valid_value();
        v["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": isl, "osl": {"value": 8.0}}
        }]);
        cfg(v)
    }

    #[test]
    fn config_v2_parity_turns_require_at_least_one_expected_turn() {
        for turns in [
            json!({"mean": 0}),
            json!({"value": 0.5}),
            json!({"mean": 0.5, "median": 0.4}),
            json!({"points": [{"value": 0.0, "weight": 3.0}, {"value": 2.0, "weight": 1.0}]}),
            json!({"peaks": [
                {"distribution": {"mean": 0.0}, "weight": 3.0},
                {"distribution": {"mean": 2.0}, "weight": 1.0}
            ]}),
        ] {
            let mut value = serde_json::to_value(cfg_with_isl(&json!({"mean": 8}))).unwrap();
            value["datasets"][0]["turns"] = turns;
            let error = validate(&cfg(value)).expect_err("silent turn flooring must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("turns expected value must be >= 1"),
                "{error}"
            );
        }
        let mut value = serde_json::to_value(cfg_with_isl(&json!({"mean": 0}))).unwrap();
        value["datasets"][0]["turns"] = json!({"mean": 1});
        validate(&cfg(value)).unwrap();
    }

    #[test]
    fn distributions_accept_oracle_forms() {
        for isl in [
            json!({"value": 8.0}),
            json!({"mean": 128.0, "stddev": 20.0, "min": 1.0, "max": 512.0}),
            // Partial parameter sets stay valid: overlays complete them and the
            // engine's DistributionSpec decode owns structural completeness.
            json!({"mean": 128.0}),
            json!({"stddev": 2.0}),
            json!({"mean": 256.0, "median": 226.0}),
            json!({"peaks": [
                {"distribution": {"mean": 256.0, "median": 214.0}, "weight": 70.0},
                {"distribution": {"mean": 2048.0, "median": 1891.0}, "weight": 30.0}
            ]}),
            json!({"points": [
                {"value": 128.0, "weight": 40.0},
                {"value": 512.0, "weight": 35.0}
            ]}),
        ] {
            validate(&cfg_with_isl(&isl))
                .unwrap_or_else(|error| panic!("oracle form {isl} must be accepted: {error}"));
        }
    }

    /// The oracle types `VideoAudioConfig.sample_rate` as `Field(ge=8.0,
    /// le=96.0)` kHz (`config/dataset/video.py:63-71` at oracle tip
    /// `a56e9873`); the accepted contract carries the same bounds. A value
    /// outside it must be refused here so `config validate` and `profile`
    /// agree, instead of both accepting it and only the dataset synthesis
    /// noticing (or silently resampling it).
    #[test]
    fn video_audio_sample_rate_outside_the_khz_contract_is_refused() {
        fn video_config() -> BenchmarkConfig {
            let mut value = valid_value();
            value["datasets"] = json!([{
                "sampling": "sequential",
                "turn_delay_ratio": 1.0,
                "type": "synthetic",
                "prompts": {"random_corpus_style": "vllm", "batch_size": 1,
                    "isl": {"value": 8.0}, "osl": {"value": 8.0}},
                "video": {
                    "batch_size": 1,
                    "duration": 1.0,
                    "fps": 4,
                    "width": 640,
                    "height": 480,
                    "format": "webm",
                    "codec": "libvpx-vp9",
                    "synth_type": "moving_shapes",
                    "audio": {"channels": 1, "depth": 16, "sample_rate": 44.1}
                }
            }]);
            cfg(value)
        }

        fn set_rate(config: &mut BenchmarkConfig, rate: f64) {
            let Dataset::Synthetic(synthetic) = &mut config.datasets.as_mut().unwrap()[0] else {
                panic!("synthetic dataset");
            };
            synthetic.video.as_mut().unwrap().audio.sample_rate = rate;
        }

        for rate in [8.0, 16.0, 44.1, 48.0, 96.0] {
            let mut config = video_config();
            set_rate(&mut config, rate);
            validate(&config)
                .unwrap_or_else(|error| panic!("rate {rate} kHz is in the contract: {error}"));
        }
        for rate in [0.0, 7.9, 96.1, 200.0, f64::NAN, f64::INFINITY] {
            let mut config = video_config();
            set_rate(&mut config, rate);
            let error = validate(&config).expect_err("a rate outside [8, 96] kHz must be refused");
            assert!(
                error.to_string().contains("[8, 96] kHz"),
                "rate {rate}: {error}"
            );
        }
    }

    #[test]
    fn distributions_reject_oracle_numeric_violations() {
        for (isl, fragment) in [
            (
                json!({"value": -1.0, "min": 5.0, "max": 1.0}),
                "min (5) must be <= max (1)",
            ),
            (json!({"mean": -1.0, "stddev": 1.0}), "mean must be >= 0"),
            (json!({"mean": 1.0, "stddev": -0.5}), "stddev must be >= 0"),
            (
                json!({"mean": 100.0, "median": 200.0}),
                "median (200) must be <= mean (100)",
            ),
            (json!({"mean": 100.0, "median": 0.0}), "median must be > 0"),
            (json!({"mean": 0.0, "median": 0.5}), "mean must be > 0"),
            (
                json!({"peaks": [{"distribution": {"value": 1.0}, "weight": 1.0}]}),
                "at least 2 entries",
            ),
            (
                json!({"peaks": [
                    {"distribution": {"value": 1.0}, "weight": -2.0},
                    {"distribution": {"value": 2.0}, "weight": 1.0}
                ]}),
                "peaks[0].weight must be a finite number >= 0",
            ),
            (
                json!({"peaks": [
                    {"distribution": {"value": 1.0}, "weight": 0.0},
                    {"distribution": {"value": 2.0}, "weight": 0.0}
                ]}),
                "weights must sum to a positive value",
            ),
            (json!({"points": []}), "points requires at least 1 point"),
            (
                json!({"points": [{"value": 128.0, "weight": 0.0}]}),
                "points[0].weight must be a finite number > 0",
            ),
            (
                json!({"points": [{"value": 128.0, "weight": -1.0}]}),
                "points[0].weight must be a finite number > 0",
            ),
        ] {
            let error = validate(&cfg_with_isl(&isl))
                .expect_err("oracle violation must be rejected")
                .to_string();
            assert!(
                error.contains(fragment),
                "{fragment:?} not in: {error} (isl: {isl})"
            );
            assert!(error.contains("dataset.prompts.isl"), "{error}");
        }
    }

    /// The oracle's `FileDataset.osl` is a typed `SamplingDistribution`
    /// (pinned ai-dynamo/aiperf @ 62510dc2b), so the shared numeric
    /// rules bind on it.
    #[test]
    fn file_osl_distribution_follows_oracle_numeric_rules() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "osl": {"mean": -8.0, "stddev": 1.0}}]);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(error.contains("dataset.osl.mean"), "{error}");
        assert!(error.contains("mean must be >= 0"), "{error}");

        value["datasets"][0]["osl"] = json!({"value": 0.0});
        validate(&cfg(value)).expect("a fixed zero osl is an oracle-legal form");
    }

    #[test]
    fn distributions_reject_violations_inside_peaks() {
        let error = validate(&cfg_with_isl(&json!({"peaks": [
            {"distribution": {"mean": -4.0, "stddev": 1.0}, "weight": 1.0},
            {"distribution": {"value": 2.0}, "weight": 1.0}
        ]})))
        .expect_err("inner peak violations must be rejected")
        .to_string();
        assert!(
            error.contains("dataset.prompts.isl.peaks[0].mean must be >= 0"),
            "{error}"
        );
    }

    #[test]
    fn distributions_walk_every_synthetic_field() {
        // The same oracle rules apply to every wire distribution, not just ISL.
        let mut v = valid_value();
        v["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm",
                "batch_size": 1,
                "isl": {"mean": 128.0, "stddev": 1.0},
                "osl": {"mean": -8.0, "stddev": 1.0}
            }
        }]);
        let error = validate(&cfg(v)).unwrap_err().to_string();
        assert!(error.contains("dataset.prompts.osl.mean"), "{error}");

        let mut v = valid_value();
        v["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"mean": 128.0, "stddev": 1.0}},
            "turns": {"mean": 3.0, "median": 9.0}
        }]);
        let error = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            error.contains("dataset.turns.median (9) must be <= mean (3)"),
            "{error}"
        );
    }

    /// A valid config whose synthetic prompts carry the given
    /// sequence-distribution entries.
    fn cfg_with_sequence_distribution(entries: &serde_json::Value) -> serde_json::Value {
        let mut v = valid_value();
        v["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm",
                "batch_size": 1,
                "isl": {"value": 8.0},
                "osl": {"value": 8.0},
                "sequence_distribution": entries
            }
        }]);
        v
    }

    #[test]
    fn sequence_distribution_accepts_valid_entries() {
        let value = cfg_with_sequence_distribution(&json!([
            {"isl": {"value": 2048.0}, "osl": {"value": 256.0}, "probability": 30.0},
            {"isl": {"mean": 8192.0, "stddev": 512.0}, "osl": {"value": 512.0}, "probability": 70.0}
        ]));
        validate(&cfg(value)).expect("valid sequence distribution");
    }

    #[test]
    fn sequence_distribution_rejects_invalid_probabilities() {
        for (entries, fragment) in [
            (
                json!([{"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 101.0}]),
                "sequence_distribution[0].probability must be a finite number in [0, 100]",
            ),
            (
                json!([
                    {"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 60.0},
                    {"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 40.5}
                ]),
                "probabilities must sum to 100",
            ),
        ] {
            let error = validate(&cfg(cfg_with_sequence_distribution(&entries)))
                .expect_err("invalid probabilities must be rejected")
                .to_string();
            assert!(error.contains(fragment), "{fragment:?} not in: {error}");
        }
        // A sum inside the sampler's np.isclose(100, rtol=1e-6, atol=1e-6)
        // tolerance stays valid: three thirds land one ULP under 100 in f64.
        let value = cfg_with_sequence_distribution(&json!([
            {"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 33.33333333333333},
            {"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 33.33333333333333},
            {"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 33.33333333333333}
        ]));
        validate(&cfg(value)).expect("sum within 1e-6 rtol/atol of 100 is accepted");
    }

    #[test]
    fn sequence_distribution_rejects_random_range_ratio_combination() {
        let mut value = cfg_with_sequence_distribution(&json!([
            {"isl": {"value": 8.0}, "osl": {"value": 8.0}, "probability": 100.0}
        ]));
        value["datasets"][0]["prompts"]["random_range_ratio"] = json!(0.5);
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(
            error.contains("random_range_ratio cannot be combined with sequence_distribution"),
            "{error}"
        );
    }

    #[test]
    fn idle_gap_cap_uses_resolved_dataset_not_engine_flag_presence() {
        for format in crate::config::model::workload_kind::builtin_graph_formats() {
            let mut value = valid_value();
            value["datasets"] = json!([{"sampling": "sequential", "options": {},
                "type": "file", "format": format, "path": "/not/opened"}]);
            value["system_idle_gap_cap_seconds"] = json!(10.0);
            validate_system_idle_gap_cap(&cfg(value)).expect("graph consumer exists");
        }
        let mut value = valid_value();
        value["replay_engine"] = json!("trajectory");
        value["system_idle_gap_cap_seconds"] = json!(10.0);
        assert!(validate_system_idle_gap_cap(&cfg(value)).is_err());
    }

    #[test]
    fn idle_gap_cap_defers_unknown_file_format_without_opening_source() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "format": null, "path": "/not/opened"}]);
        value["system_idle_gap_cap_seconds"] = json!(0.0);
        let mut config = cfg(value);
        validate_system_idle_gap_cap(&config).expect("runtime resolves the file format");
        for cap in [-1.0, f64::NAN, f64::INFINITY] {
            config.system_idle_gap_cap_seconds = Some(cap);
            let error = validate_system_idle_gap_cap(&config)
                .unwrap_err()
                .to_string();
            assert!(error.contains("finite and non-negative"), "{error}");
        }
    }

    #[test]
    fn weka_replay_guard_does_not_claim_unrelated_public_formats() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential",
            "type":"public", "name":"org/weka-text", "format":"hf",
            "source":{"type":"hugging_face", "dataset":"org/weka-text"},
            "options":{"text_column":"text"}
        }]);
        validate_weka_replay_options(&cfg(value)).unwrap();
    }

    #[test]
    fn weka_trajectory_ignore_admission_matches_runtime_selector_spellings() {
        for semantics in [
            None,
            Some(""),
            Some("  "),
            Some("trajectory"),
            Some("TRAJECTORY"),
            Some(" trajectory "),
        ] {
            let mut value = valid_value();
            value["replay_engine"] = json!(semantics);
            value["ignore_trace_delays"] = json!(true);
            value["datasets"] = json!([{"sampling": "sequential", "options": {}, "type":"file", "path":"/does/not/exist", "format":"weka_trace"}]);
            validate_weka_replay_options(&cfg(value)).unwrap_or_else(|error| {
                panic!("selector {semantics:?} refused ignore-delays: {error}")
            });
        }
    }

    #[test]
    fn weka_ignore_trace_delays_is_admitted_on_graph_and_trajectory() {
        // Both engines suppress recorded pacing without discarding causal
        // structure. Fixed-schedule runs keep their absolute recorded offsets.
        let weka_dataset = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/does/not/exist", "format": "weka_trace"}]);
        for engine in ["graph", "trajectory"] {
            let mut value = valid_value();
            value["replay_engine"] = json!(engine);
            value["ignore_trace_delays"] = json!(true);
            value["datasets"] = weka_dataset.clone();
            validate(&cfg(value))
                .unwrap_or_else(|error| panic!("{engine} refused ignore-delays: {error}"));
        }
    }

    #[test]
    fn weka_replay_options_fail_before_loading_on_both_arms() {
        for semantics in ["graph", "trajectory"] {
            for dataset in [
                json!({"sampling": "sequential", "options": {}, "type":"file", "path":"/does/not/exist", "format":"weka_trace"}),
                json!({"sampling": "sequential", "options": {}, "type":"public", "name":"weka_hf", "format":"weka_trace", "source":{"type":"huggingface", "dataset":"fixture"}}),
                json!({"sampling": "sequential", "options": {}, "type":"public", "name":"generic-source", "format":"weka_trace", "source":{"type":"huggingface", "dataset":"fixture"}}),
            ] {
                let mut value = valid_value();
                value["replay_engine"] = json!(semantics);
                value["datasets"] = json!([dataset]);
                let mut ignored = value.clone();
                ignored["ignore_trace_delays"] = json!(true);
                validate_weka_replay_options(&cfg(ignored))
                    .unwrap_or_else(|error| panic!("{semantics} refused ignore-delays: {error}"));
                for cap in [json!(0), json!(1.5), serde_json::Value::Null] {
                    value["datasets"][0]["options"] = json!({"inter_turn_delay_cap_seconds":cap});
                    validate_weka_replay_options(&cfg(value.clone())).unwrap();
                }
                for cap in [json!(-1), json!("1.5"), json!(true)] {
                    value["datasets"][0]["options"] = json!({"inter_turn_delay_cap_seconds":cap});
                    assert!(
                        validate_weka_replay_options(&cfg(value.clone()))
                            .unwrap_err()
                            .to_string()
                            .contains("finite non-negative range")
                    );
                }
                value["datasets"][0]["options"] = json!({"typo":true});
                assert!(
                    validate_weka_replay_options(&cfg(value.clone()))
                        .unwrap_err()
                        .to_string()
                        .contains("unsupported WEKA loader option")
                );
                value["datasets"][0]["options"] = json!({});
                value["datasets"][0]["synthesis"] = json!({"max_isl":100});
                assert!(
                    validate_weka_replay_options(&cfg(value.clone()))
                        .unwrap_err()
                        .to_string()
                        .contains("--max-context-length")
                );
            }
        }
    }

    #[test]
    fn weka_nested_timestamp_basis_requires_weka_scope() {
        // Unset basis needs no scope check on any dataset kind.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "entries": 1
        }]);
        assert!(validate(&cfg(value.clone())).is_ok());

        // File datasets accept the basis only for weka_trace/single_turn formats.
        for format in ["weka_trace", "single_turn"] {
            value["datasets"][0]["format"] = json!(format);
            value["datasets"][0]["weka_nested_timestamp_basis"] = json!("relative");
            assert!(
                validate(&cfg(value.clone())).is_ok(),
                "format {format} must accept the basis"
            );
        }
        value["datasets"][0]["format"] = json!("mooncake_trace");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains(
                "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies to Weka traces; got format mooncake_trace."
            ),
            "{error}"
        );
        // An omitted format is also out of scope, mirroring the upstream
        // validator, which rejects format=None.
        value["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("format");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains(
                "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies to Weka traces; got format None."
            ),
            "{error}"
        );

        // Public datasets accept the basis only for Weka-named datasets.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "weka_hf", "format": "weka_trace",
            "source": {"type": "hugging_face", "dataset": "weka"},
            "weka_nested_timestamp_basis": "absolute", "entries": 1
        }]);
        assert!(validate(&cfg(value.clone())).is_ok());
        value["datasets"][0]["name"] = json!("sharegpt");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains(
                "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies to Weka public datasets; got dataset sharegpt."
            ),
            "{error}"
        );

        // Misspellings are rejected with the closed-set diagnostic.
        value["datasets"][0]["name"] = json!("weka_hf");
        value["datasets"][0]["weka_nested_timestamp_basis"] = json!("relativ"); // codespell:ignore
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(
            error.contains(
                "weka_nested_timestamp_basis must be 'auto', 'absolute', or 'relative'; got \"relativ\"" // codespell:ignore
            ),
            "{error}"
        );
    }

    #[test]
    fn h_cua_perf_rejects_ignore_trace_delays() {
        // The flag is inert without the dataset either way.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "h_cua_perf", "format": "h_cua_perf",
            "source": {"type": "hugging_face", "dataset": "Hcompany/h_cua_perf"},
            "entries": 1
        }]);
        assert!(validate(&cfg(value.clone())).is_ok());

        // Rejected for h_cua_perf, with the oracle's guidance
        // (pinned ai-dynamo/aiperf @ 30e1005d6).
        value["ignore_trace_delays"] = json!(true);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("--ignore-trace-delays applies to the Weka loaders only"),
            "{error}"
        );
        assert!(
            error.contains("--inter-turn-delay-cap-seconds 0"),
            "{error}"
        );

        // Name normalization matches the oracle's `--public-dataset` enum
        // parse (lowercase, dashes to underscores).
        value["datasets"][0]["name"] = json!("H-CUA-Perf");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("--ignore-trace-delays applies to the Weka loaders only"),
            "{error}"
        );

        // Still accepted for the Weka loaders it applies to.
        value["datasets"][0]["name"] = json!("semianalysis_cc_traces_weka");
        value["datasets"][0]["format"] = json!("weka_trace");
        value["replay_engine"] = json!("graph");
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn h_cua_perf_file_rejects_ignore_trace_delays_with_oracle_message() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/build.jsonl.zst", "format": "h_cua_perf"
        }]);
        assert!(validate(&cfg(value.clone())).is_ok());
        value["ignore_trace_delays"] = json!(true);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert_eq!(
            error,
            "HCuaPerf: --ignore-trace-delays applies to the Weka loaders only; use \
            --inter-turn-delay-cap-seconds 0 to send each session's turns back to back"
        );
        // The registry selects the loader by the normalized format name, so an
        // alias spelling selects the same loader and must be refused by the
        // same rule.
        for spelling in ["H_CUA_PERF", "h-cua-perf"] {
            value["datasets"][0]["format"] = json!(spelling);
            let error = validate(&cfg(value.clone())).unwrap_err().to_string();
            assert_eq!(
                error,
                "HCuaPerf: --ignore-trace-delays applies to the Weka loaders only; use \
                --inter-turn-delay-cap-seconds 0 to send each session's turns back to back",
                "format {spelling} must be refused"
            );
        }
        value["datasets"][0]["format"] = json!("weka_trace");
        value["replay_engine"] = json!("graph");
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn max_context_length_requires_a_consuming_format() {
        // Absent synthesis needs no scope check on any format.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "entries": 1
        }]);
        assert!(validate(&cfg(value.clone())).is_ok());

        // The recorded Weka-style compilers consume the filter; single_turn
        // stays accepted because a file Weka trace is content-auto-detected
        // under it and the value is inert otherwise.
        value["datasets"][0]["synthesis"] = json!({"max_context_length": 8000});
        for format in ["weka_trace", "single_turn", "tracelab", "dynamo_trace"] {
            value["datasets"][0]["format"] = json!(format);
            assert!(
                validate(&cfg(value.clone())).is_ok(),
                "format {format} must accept max_context_length"
            );
        }
        value["datasets"][0]["format"] = json!("mooncake_trace");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains(
                "max_context_length (--max-context-length) is only consumed by the recorded Weka-style trace compilers (format weka_trace, tracelab, or dynamo_trace); got format mooncake_trace."
            ),
            "{error}"
        );
        // An omitted format mirrors the oracle's single_turn default: a file
        // Weka trace arrives under it via content auto-detection.
        value["datasets"][0]
            .as_object_mut()
            .unwrap()
            .remove("format");
        assert!(validate(&cfg(value.clone())).is_ok());

        // Public datasets accept the filter only for Weka-named datasets.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "weka_hf", "format": "weka_trace",
            "source": {"type": "hugging_face", "dataset": "weka"},
            "synthesis": {"max_context_length": 8000}, "entries": 1
        }]);
        assert!(validate(&cfg(value.clone())).is_ok());
        value["datasets"][0]["name"] = json!("sharegpt");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains(
                "max_context_length (--max-context-length) is only consumed by the recorded Weka trace compilers; got dataset sharegpt."
            ),
            "{error}"
        );
        // The name is only the oracle's proxy: the selected format must also be
        // one that consumes the cap. A Weka-looking public name routed to
        // `aiperf_trace` (whose compiler ignores the value) is refused.
        value["datasets"][0]["name"] = json!("review-weka");
        value["datasets"][0]["format"] = json!("aiperf_trace");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("got public dataset review-weka with format aiperf_trace."),
            "{error}"
        );
        // Control: the same Weka-looking name on a consuming format is accepted.
        // `dynamo_trace` is deliberately absent — its adapter rejects every
        // public source, so it is not a public consuming format.
        for format in ["weka_trace", "tracelab"] {
            value["datasets"][0]["format"] = json!(format);
            assert!(
                validate(&cfg(value.clone())).is_ok(),
                "public format {format} must accept max_context_length"
            );
        }
        // And the format that consumes the cap only for file sources is refused
        // on the public arm, even though the file arm accepts it.
        value["datasets"][0]["format"] = json!("dynamo_trace");
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("got public dataset review-weka with format dynamo_trace."),
            "{error}"
        );
    }

    /// An `Export` policy carrying the given plugin exporter IDs.
    fn export_with_plugin_exporters(ids: &[&str]) -> crate::config::model::export::Export {
        crate::config::model::export::Export {
            visibility: Default::default(),
            genai_perf: crate::config::model::export::GenaiPerf {
                enabled: false,
                json: false,
                csv: false,
            },
            console_txt: crate::config::model::export::ConsoleTxt {
                enabled: false,
                width: 140,
                title: "NVIDIA AIPerf".to_string(),
                metrics: Default::default(),
                model_names: Vec::new(),
                trace_timing: false,
                gpu_telemetry: false,
                usage_diff_threshold_pct: 10.0,
                osl_mismatch_threshold_pct: 5.0,
                osl_mismatch_max_tokens: 50.0,
            },
            otel: None,
            mlflow: None,
            wandb: None,
            server_metrics: None,
            parquet: None,
            plugin_exporters: ids
                .iter()
                .map(|id| crate::config::model::export::PluginExport {
                    id: (*id).to_string(),
                    parameters: serde_json::Value::Null,
                })
                .collect(),
        }
    }

    #[test]
    fn plugin_transport_id_with_traversal_rejected() {
        let mut c = cfg(valid_value());
        c.transport = Some(Transport::Plugin {
            id: "../../../etc/x".to_string(),
            parameters: serde_json::Value::Null,
        });
        let err = validate(&c).expect_err("traversal plugin transport id must be rejected");
        assert!(err.to_string().contains("transport.id"), "{err}");
    }

    #[test]
    fn plugin_exporter_id_with_traversal_rejected() {
        let mut c = cfg(valid_value());
        c.export = Some(export_with_plugin_exporters(&["../../../etc/x"]));
        let err = validate(&c).expect_err("traversal plugin exporter id must be rejected");
        assert!(
            err.to_string().contains("export.plugin_exporters[].id"),
            "{err}"
        );
    }

    #[test]
    fn non_empty_plugin_exporters_refused_rather_than_ignored() {
        let mut c = cfg(valid_value());
        c.export = Some(export_with_plugin_exporters(&["vendor/metrics-out:1.0"]));
        let err =
            validate(&c).expect_err("configured plugin exporter must not be silently ignored");
        assert!(err.to_string().contains("not supported yet"), "{err}");

        c.export = Some(export_with_plugin_exporters(&[]));
        assert!(validate(&c).is_ok());
    }

    #[test]
    fn verbatim_system_prompt_acceptance_does_not_depend_on_endpoint_id() {
        for endpoint_type in ["chat", "completions", "vendor/custom-endpoint"] {
            let mut value = valid_value();
            value["endpoint"]["type"] = json!(endpoint_type);
            value["datasets"] = json!([{
                "type": "file",
                "system_prompt": "exact prompt",
                "sampling": "sequential",
                "options": {},
                "path": "/tmp/dataset.jsonl"
            }]);
            assert!(validate(&cfg(value)).is_ok(), "{endpoint_type}");
        }
    }

    #[test]
    fn verbatim_system_prompt_conflicts_with_synthetic_system_and_prefix_pool() {
        for prefix_prompts in [
            json!({"shared_system_length": 12}),
            json!({"pool_size": 2, "length": 12}),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([{
                "type": "synthetic",
                "system_prompt": "exact prompt",
                "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"value": 8.0}},
                "prefix_prompts": prefix_prompts,
                "sampling": "sequential",
                "turn_delay_ratio": 1.0
            }]);
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(error.contains("mutually exclusive"), "{error}");
        }

        let mut value = valid_value();
        value["datasets"] = json!([{
            "type": "synthetic",
            "system_prompt": "exact prompt",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"value": 8.0}},
            "prefix_prompts": {"user_context_length": 12},
            "sampling": "sequential",
            "turn_delay_ratio": 1.0
        }]);
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn verbatim_system_prompt_satisfies_warmup_isolation_system() {
        let mut without_system = valid_value();
        without_system["datasets"] = synthetic_with_cache_bust("warmup_isolation_system");
        let error = validate(&cfg(without_system)).unwrap_err().to_string();
        assert!(error.contains("requires a shared system prompt"), "{error}");

        let mut with_system = valid_value();
        with_system["datasets"] = synthetic_with_cache_bust("warmup_isolation_system");
        with_system["datasets"][0]["system_prompt"] = json!("exact prompt");
        assert!(validate(&cfg(with_system)).is_ok());
    }

    /// `prefix_prompts.shared_system_length` is the other statically-present
    /// system slot, so it satisfies the warmup-isolation system target exactly
    /// as a verbatim prompt does. The first-turn target has no system-slot
    /// requirement at all (Python
    /// `validate_warmup_isolation_system_requires_shared_system_prompt`).
    #[test]
    fn shared_system_length_satisfies_warmup_isolation_system() {
        let mut shared = valid_value();
        shared["datasets"] = synthetic_with_cache_bust("warmup_isolation_system");
        shared["datasets"][0]["prefix_prompts"] = json!({"shared_system_length": 12});
        validate(&cfg(shared)).expect("shared_system_length supplies the system slot");

        let mut first_turn = valid_value();
        first_turn["datasets"] = synthetic_with_cache_bust("warmup_isolation_first_turn");
        validate(&cfg(first_turn)).expect("warmup_isolation_first_turn needs no system prompt");
    }

    #[test]
    fn duplicate_phase_name_case_insensitive_rejected() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "P", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "p", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("duplicate phase name"), "{err}");
    }

    #[test]
    fn control_hooks_preserve_profiling_phase_validation() {
        for phases in [
            serde_json::Value::Null,
            json!([{
                "name": "warmup", "kind": "warmup", "exclude_from_results": true,
                "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1
            }]),
        ] {
            let mut value = valid_value();
            value["phases"] = phases;
            value["transport"] = json!({"type": "grpc"});
            value["endpoint"]["server_profiler"] = json!({});
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(error.contains("a 'profiling' phase is required"), "{error}");
        }
    }

    #[test]
    fn missing_profiling_phase_rejected() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("profiling"), "{err}");
    }

    #[test]
    fn finite_replay_rejects_a_legacy_engine_on_a_scheduled_dataset() {
        let mut v = valid_value();
        v["replay_engine"] = json!("trajectory");
        v["finite_replay"] = json!(true);
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "concurrency", "concurrency": 8}
        ]);
        let error = validate(&cfg(v))
            .expect_err("finite replay on a scheduled dataset must be rejected")
            .to_string();
        assert!(
            error.contains(
                "finite_replay requires a weka_trace dataset on the trajectory replay engine"
            ),
            "{error}"
        );
    }

    #[test]
    fn profiling_phase_without_stop_rejected() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "concurrency", "concurrency": 8}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("requests"), "{err}");
    }

    #[test]
    fn warmup_requests_per_lane_self_bounds_only_a_warmup_role() {
        let mut value = valid_value();
        value["replay_engine"] = json!("graph");
        value["datasets"] = json!([{
            "sampling": "sequential", "options": {}, "type": "file",
            "format": "weka_trace", "path": "/finite.jsonl"
        }]);
        value["phases"][0]
            .as_object_mut()
            .unwrap()
            .remove("requests");
        value["phases"][0]["warmup_requests_per_lane"] = json!(1);

        let profiling = cfg(value);
        let expected = "Phase 'profiling': at least one of 'requests', 'duration', or 'sessions' must be specified";
        for outcome in [validate_phase_stops(&profiling), validate(&profiling)] {
            assert_eq!(
                outcome
                    .expect_err("warmup metadata must not stop-bound profiling")
                    .to_string(),
                expected
            );
        }

        // Avoid the finite-graph exemption so this control proves the quota
        // itself still self-bounds a kindless custom phase whose exclusion
        // from results gives it the semantic warmup role.
        let mut value = valid_value();
        value["replay_engine"] = json!("trajectory");
        value["phases"] = json!([
            {"name": "cache-prime", "exclude_from_results": true,
             "seamless": false, "type": "concurrency", "concurrency": 8,
             "warmup_requests_per_lane": 1},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 8}
        ]);
        let warmup = cfg(value);
        validate_phase_stops(&warmup).expect("the warmup quota is a stop");
        validate(&warmup).expect("the warmup quota remains valid");
    }

    #[test]
    fn unbound_graph_warmup_is_finite_but_other_phases_keep_stop_refusal() {
        let mut graph = valid_value();
        graph["replay_engine"] = json!("graph");
        graph["phases"] = json!([
            {"exclude_from_results": false, "seamless": false, "name": "cache-prime", "kind": "warmup", "type": "concurrency", "concurrency": 2},
            {"exclude_from_results": false, "seamless": false, "name": "profiling", "type": "concurrency", "concurrency": 2, "requests": 2}
        ]);
        for format in crate::config::model::workload_kind::builtin_graph_formats() {
            graph["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "format": format, "path": "/finite.jsonl"}]);
            validate_phase_stops(&cfg(graph.clone()))
                .expect("finite graph warmup has intrinsic stop");
            let mut profiling = graph.clone();
            profiling["phases"][1]
                .as_object_mut()
                .unwrap()
                .remove("requests");
            let outcome = validate_phase_stops(&cfg(profiling));
            if *format == "agent_recording" {
                // A recorded replay corpus is finite: the corpus bounds the
                // phase, so no declared stop is required.
                outcome.expect("recorded replay profiling needs no declared stop");
            } else {
                let error = outcome.unwrap_err().to_string();
                assert_eq!(
                    error,
                    "Phase 'profiling': at least one of 'requests', 'duration', or 'sessions' must be specified",
                    "{format}"
                );
            }
        }
        for mut ordinary in [valid_value(), agent_value()] {
            ordinary["phases"] = graph["phases"].clone();
            let error = validate_phase_stops(&cfg(ordinary))
                .unwrap_err()
                .to_string();
            assert_eq!(
                error,
                "Phase 'cache-prime': at least one of 'requests', 'duration', or 'sessions' must be specified"
            );
        }
        for format in ["single_turn", "multi_turn", "not_registered"] {
            let mut linear = graph.clone();
            linear["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "format": format, "path": "/linear.jsonl"}]);
            assert!(
                validate_phase_stops(&cfg(linear))
                    .unwrap_err()
                    .to_string()
                    .contains("Phase 'cache-prime': at least one")
            );
        }
        graph["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "format": "weka_trace", "path": "/finite.jsonl"}]);
        graph["replay_engine"] = json!("trajectory");
        assert!(
            validate_phase_stops(&cfg(graph))
                .unwrap_err()
                .to_string()
                .contains("Phase 'cache-prime': at least one")
        );
    }

    #[test]
    fn agentic_cache_warmup_duration_does_not_satisfy_the_stop_condition() {
        // The oracle @ 62510dc2b and its fork 754356e9a both
        // count only requests/duration/sessions: agentic_cache_warmup_duration
        // is phase metadata the timing layer reads, never a stop condition.
        // replay_engine admits the warmup substage so the stop check is the
        // only gate under test.
        let mut v = valid_value();
        v["replay_engine"] = json!("trajectory");
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "concurrency", "concurrency": 8,
             "agentic_cache_warmup_duration": 30.0}
        ]);
        let err = validate(&cfg(v))
            .expect_err("a phase whose only stop is agentic_cache_warmup_duration must be rejected")
            .to_string();
        assert!(
            err.contains("at least one of 'requests', 'duration', or 'sessions'"),
            "{err}"
        );
    }

    #[test]
    fn agentic_cache_warmup_duration_self_bounds_a_warmup_kind_phase() {
        // Native-only surface (no oracle counterpart — both oracles read the
        // field off the PROFILING phase): a warmup-KIND phase self-bounded by
        // `agentic_cache_warmup_duration` is valid. The runtime consumes it as
        // the warmup-phase cache-pressure deadline
        // (aiperf_workloads::graph::phase_runtime `build_pressure_recycle`).
        // The exemption is gated on the warmup ROLE; the stricter rule stands
        // for non-warmup phases (the test above).
        let mut v = valid_value();
        v["replay_engine"] = json!("trajectory");
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "type": "concurrency", "concurrency": 8,
             "agentic_cache_warmup_duration": 30.0},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 8}
        ]);
        validate(&cfg(v))
            .expect("a warmup-kind phase self-bounded by agentic_cache_warmup_duration is valid");
    }

    #[test]
    fn phase_without_stop_allowed_when_scenario_set() {
        let mut v = valid_value();
        v["scenario"] = json!("some-scenario");
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "concurrency", "concurrency": 8}
        ]);
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn fixed_schedule_profiling_phase_without_stop_allowed() {
        // FixedSchedule's replay schedule is its own stop condition, so a
        // profiling fixed_schedule phase with no requests/duration/sessions is
        // valid (Python `_stop_condition_required` is False for this type).
        let mut v = valid_value();
        v["datasets"] = json!([
            {"type": "file", "sampling": "sequential", "options": {}, "path": "/tmp/t.jsonl"}
        ]);
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "fixed_schedule", "auto_offset": true}
        ]);
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn adaptive_scale_phase_without_stop_rejected() {
        // adaptive_scale does NOT exempt a phase from the stop-condition
        // requirement; the gate is purely the phase type (Python invariant).
        // The observable rejection is the adaptive-scale rule's own `duration`
        // requirement (a duration is itself a stop condition): the oracle's
        // inherited mixin validator runs ahead of `_validate_phase_constraints`'
        // generic stop rule (pinned ai-dynamo/aiperf @ 62510dc2b), so the
        // adaptive-scale error surfaces first.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "concurrency", "concurrency": 8,
             "adaptive_scale": {
                 "control_variable": "concurrency",
                 "minimum": 1, "maximum": 64,
                 "assessment_period_seconds": 10.0,
                 "sustain_duration_seconds": 5.0,
                 "min_completed_requests": 100,
                 "strategy_type": "sla",
                 "step_policy": "linear",
                 "base_step": 1,
                 "max_step_multiplier": 4,
                 "step_percent": 10.0,
                 "sla_filters": []
             }}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("Phase 'profiling': adaptive_scale requires an explicit duration"),
            "{err}"
        );
        assert!(!err.contains("at least one of 'requests'"), "{err}");
    }

    /// Minimal valid `adaptive_scale` block, overridable per test.
    ///
    /// Carries one SLA filter so full-`validate()` tests reach the rule they
    /// target instead of stopping at the required-field check.
    fn adaptive_scale_json(control_variable: &str, minimum: i64) -> serde_json::Value {
        json!({
            "control_variable": control_variable,
            "minimum": minimum, "maximum": 64,
            "assessment_period_seconds": 10.0,
            "sustain_duration_seconds": 5.0,
            "min_completed_requests": 100,
            "strategy_type": "sla",
            "step_policy": "linear",
            "base_step": 1,
            "max_step_multiplier": 4,
            "step_percent": 10.0,
            "sla_filters": [
                {"metric_tag": "request_latency", "stat": "p99", "op": "le", "threshold": 1000.0}
            ]
        })
    }

    #[test]
    fn adaptive_scale_without_duration_rejected() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("duration"), "{err}");
    }

    #[test]
    fn adaptive_scale_concurrency_min_exceeds_target_rejected() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 16)}
        ]);
        let err = validate_adaptive_scale_bounds(&cfg(v))
            .unwrap_err()
            .to_string();
        assert!(err.contains("concurrency"), "{err}");
    }

    #[test]
    fn adaptive_scale_maximum_must_strictly_exceed_minimum_for_every_control() {
        for variable in [
            "concurrency",
            "prefill_concurrency",
            "request_rate",
            "users",
        ] {
            for (minimum, maximum) in [(1, 1), (2, 1), (1, 2)] {
                let mut value = valid_value();
                value["phases"][0]["duration"] = json!(30.0);
                if variable == "prefill_concurrency" {
                    value["phases"][0]["prefill_concurrency"] = json!(1);
                }
                if variable == "request_rate" {
                    value["phases"][0]["type"] = json!("poisson");
                    value["phases"][0]["rate"] = json!(5.0);
                } else if variable == "users" {
                    value["phases"][0]["type"] = json!("user_centric");
                    value["phases"][0]["users"] = json!(4);
                    value["phases"][0]["rate"] = json!(5.0);
                }
                value["phases"][0]["adaptive_scale"] = adaptive_scale_json(variable, minimum);
                value["phases"][0]["adaptive_scale"]["maximum"] = json!(maximum);
                let result = validate(&cfg(value));
                if maximum > minimum {
                    result.expect("strict nonempty control range is admitted");
                } else {
                    let error = result.expect_err("empty or reversed control range");
                    assert!(
                        error
                            .to_string()
                            .contains("control.max must be > control.min"),
                        "{variable}: {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_scale_multifaults_follow_the_wired_oracle_order() {
        let base = || {
            let mut value = valid_value();
            value["phases"][0]["duration"] = json!(30.0);
            value["phases"][0]["adaptive_scale"] = adaptive_scale_json("prefill_concurrency", 1);
            value
        };
        let error = |value| validate(&cfg(value)).unwrap_err().to_string();
        let mut value = base();
        value["phases"][0]["type"] = json!("fixed_schedule");
        value["phases"][0]["auto_offset"] = json!(true);
        value["phases"][0]["adaptive_scale"]["sla_filters"] = json!([]);
        assert!(error(value.clone()).contains("requires phase-level sla filters"));
        value["phases"][0]["duration"] = serde_json::Value::Null;
        assert!(error(value).contains("requires an explicit duration"));

        let mut value = base();
        value["phases"][0]["type"] = json!("fixed_schedule");
        value["phases"][0]["auto_offset"] = json!(true);
        value["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
        assert!(error(value).contains("not defined for fixed_schedule"));

        let mut value = base();
        value["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
        assert!(error(value).contains("cannot be combined with prefill_ramp"));

        let mut value = base();
        value["phases"][0]["adaptive_scale"] = adaptive_scale_json("concurrency", 1);
        value["phases"][0]["exclude_from_results"] = json!(true);
        assert!(error(value).contains("exclude_from_results must be false for kind 'profiling'"));
    }

    #[test]
    fn adaptive_scale_with_duration_and_valid_bounds_accepted() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        validate_adaptive_scale_bounds(&cfg(v)).unwrap();
    }

    /// A phase whose shape already targets the adaptive axis must not also
    /// carry a ramp on it: the runtime refuses the pair in
    /// `ramp_adaptive.rs::adaptive_runtime_extension`, and the oracle refuses
    /// it statically in `_infer_*_control_max`. `config validate` must refuse
    /// it too, or it blesses a config `profile` then kills.
    #[test]
    fn adaptive_scale_refuses_a_ramp_on_its_own_control_axis() {
        for (variable, ramp_key, expected) in [
            (
                "concurrency",
                "concurrency_ramp",
                "adaptive_scale cannot be combined with concurrency_ramp",
            ),
            (
                "prefill_concurrency",
                "prefill_ramp",
                "adaptive_scale control.variable=prefill_concurrency cannot be combined \
                 with prefill_ramp",
            ),
            (
                "request_rate",
                "rate_ramp",
                "adaptive_scale control.variable=request_rate cannot be combined with rate_ramp",
            ),
        ] {
            let mut phase = json!({
                "name": "profiling", "kind": "profiling", "exclude_from_results": false,
                "seamless": false, "requests": 100, "duration": 30.0,
                "type": "poisson", "rate": 5.0, "concurrency": 8,
                "adaptive_scale": adaptive_scale_json(variable, 1)
            });
            phase[ramp_key] = json!({"duration": 5.0, "strategy": "linear"});
            let mut v = valid_value();
            v["phases"] = json!([phase]);
            let err = validate_adaptive_scale_ramp_conflicts(&cfg(v))
                .expect_err(variable)
                .to_string();
            assert!(err.contains(expected), "{variable}: {err}");
        }
    }

    #[test]
    fn adaptive_scale_request_rate_refuses_rate_series() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "poisson", "rate": 5.0, "concurrency": 8,
             "rate_series": {"points": [{"qps": 5.0, "time_s": 0.0},
                                        {"qps": 9.0, "time_s": 10.0}]},
             "adaptive_scale": adaptive_scale_json("request_rate", 1)}
        ]);
        let err = validate_adaptive_scale_ramp_conflicts(&cfg(v))
            .expect_err("rate_series")
            .to_string();
        assert!(
            err.contains(
                "adaptive_scale control.variable=request_rate cannot be combined with rate_series"
            ),
            "{err}"
        );
    }

    /// The prefill controller retargets a share of the session cap, so a phase
    /// that authors no cap cannot host it. The runtime says so in
    /// `ramp_adaptive.rs`; the oracle says so in `_infer_prefill_control_max`.
    #[test]
    fn adaptive_scale_prefill_concurrency_requires_a_concurrency_target() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "poisson", "rate": 5.0,
             "adaptive_scale": adaptive_scale_json("prefill_concurrency", 1)}
        ]);
        let err = validate_adaptive_scale_ramp_conflicts(&cfg(v))
            .expect_err("no concurrency target")
            .to_string();
        assert!(
            err.contains("adaptive_scale prefill_concurrency requires concurrency"),
            "{err}"
        );
    }

    /// Wiring: the full `validate()` pass — the one `config validate` and
    /// `profile` both run — must reach the new admission, not just the helper.
    #[test]
    fn full_validate_reaches_adaptive_scale_ramp_admission() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "concurrency_ramp": {"duration": 5.0, "strategy": "linear"},
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        let err = validate(&cfg(v)).expect_err("wired").to_string();
        assert!(
            err.contains("adaptive_scale cannot be combined with concurrency_ramp"),
            "{err}"
        );
    }

    /// Non-vacuity: a ramp on an axis the controller does not drive stays
    /// legal, and so does the same adaptive block with no ramp at all.
    #[test]
    fn adaptive_scale_accepts_a_ramp_on_an_unrelated_axis() {
        for ramp in [Some("rate_ramp"), Some("prefill_ramp"), None] {
            let mut phase = json!({
                "name": "profiling", "kind": "profiling", "exclude_from_results": false,
                "seamless": false, "requests": 100, "duration": 30.0,
                "type": "poisson", "rate": 5.0, "concurrency": 8,
                "adaptive_scale": adaptive_scale_json("concurrency", 1)
            });
            if let Some(ramp) = ramp {
                phase[ramp] = json!({"duration": 5.0, "strategy": "linear"});
            }
            let mut v = valid_value();
            v["phases"] = json!([phase]);
            validate_adaptive_scale_ramp_conflicts(&cfg(v)).unwrap_or_else(|error| {
                panic!("{ramp:?} should not conflict with control.variable=concurrency: {error}")
            });
        }
    }

    /// A rate phase that authors a session cap can host the prefill
    /// controller; the effective-target helper must not refuse it.
    #[test]
    fn adaptive_scale_prefill_concurrency_accepts_an_authored_cap() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "poisson", "rate": 5.0, "concurrency": 8, "prefill_concurrency": 2,
             "adaptive_scale": adaptive_scale_json("prefill_concurrency", 1)}
        ]);
        validate_adaptive_scale_ramp_conflicts(&cfg(v)).unwrap();
    }

    /// The user-centric workload owns no prefill admission pool, so the
    /// prefill controller is refused there before the ramp check runs.
    #[test]
    fn adaptive_scale_prefill_concurrency_refused_on_user_centric() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "user_centric", "rate": 5.0, "users": 4, "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("prefill_concurrency", 1)}
        ]);
        let err = validate(&cfg(v))
            .expect_err("user_centric prefill control must precede its excessive maximum")
            .to_string();
        assert!(
            err.contains("adaptive prefill control is not exposed on user_centric phases"),
            "{err}"
        );
    }

    /// `ramp_adaptive.rs::adaptive_run_config` refuses the controller on a
    /// phase whose dispatch it cannot retarget; the oracle refuses
    /// `fixed_schedule` statically. Both must be reachable from `config
    /// validate`.
    #[test]
    fn adaptive_scale_refuses_phases_it_cannot_retarget() {
        let mut fixed = valid_value();
        fixed["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "type": "fixed_schedule", "auto_offset": true,
             "duration": 30.0,
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        let err = validate_adaptive_scale_phase_type(&cfg(fixed))
            .expect_err("fixed_schedule")
            .to_string();
        assert!(
            err.contains("adaptive_scale is not defined for fixed_schedule"),
            "{err}"
        );

        let mut source_paced = valid_value();
        source_paced["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "source_paced",
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        let err = validate_adaptive_scale_phase_type(&cfg(source_paced))
            .expect_err("source_paced")
            .to_string();
        assert!(
            err.contains("adaptive_scale is not defined for fixed_schedule or source_paced"),
            "{err}"
        );

        // An authored `timing_mode: agentic_replay` is projected away before the
        // phase factories see the phase (the typed conversion has no timing-mode
        // field), so it still executes as its authored kind. Refusing it here
        // would be a false refusal.
        let mut agentic = valid_value();
        agentic["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8, "timing_mode": "agentic_replay",
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        validate_adaptive_scale_phase_type(&cfg(agentic))
            .expect("authored timing_mode must not be refused");

        // Non-vacuity: an ordinary concurrency phase still passes.
        let mut plain = valid_value();
        plain["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        validate_adaptive_scale_phase_type(&cfg(plain)).unwrap();
    }

    #[test]
    fn adaptive_scale_refuses_derived_trajectory_weka_agentic_replay() {
        for engine in [None, Some("trajectory"), Some("graph")] {
            let mut value = valid_value();
            value["datasets"] = json!([{
                "type": "file", "format": "weka_trace", "path": "/trace.json",
                "sampling": "sequential", "options": {}
            }]);
            value["phases"][0]["duration"] = json!(30.0);
            value["phases"][0]["adaptive_scale"] = adaptive_scale_json("concurrency", 1);
            if let Some(engine) = engine {
                value["replay_engine"] = json!(engine);
            }
            if engine == Some("graph") {
                validate(&cfg(value)).expect("explicit graph preserves authored concurrency");
            } else {
                let error =
                    validate(&cfg(value.clone())).expect_err("trajectory lowers to agentic");
                assert!(
                    error
                        .to_string()
                        .contains("trajectory replay engine (agentic_replay)"),
                    "{error}"
                );
                value["phases"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("adaptive_scale");
                validate(&cfg(value)).expect("trajectory without adaptive controls remains valid");
            }
        }
    }

    /// `ramp_adaptive.rs:274-282` refuses `request_rate` control on anything
    /// but a rate-controlled phase. A concurrency phase authors no rate for
    /// the controller to retarget, so the run would execute with the
    /// controller driving an axis the phase does not have.
    #[test]
    fn adaptive_scale_request_rate_refused_on_concurrency_phase() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("request_rate", 1)}
        ]);
        let err = validate(&cfg(v))
            .expect_err("concurrency has no rate")
            .to_string();
        assert!(
            err.contains("control.variable=request_rate requires a rate-controlled phase"),
            "{err}"
        );
    }

    /// `ramp_adaptive.rs:289-292` refuses `users` control outside a
    /// `user_centric` phase. There is no user set for the controller to size,
    /// so it would have no target to steer toward.
    #[test]
    fn adaptive_scale_users_refused_on_concurrency_phase() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("users", 1)}
        ]);
        let err = validate(&cfg(v))
            .expect_err("concurrency has no users")
            .to_string();
        assert!(
            err.contains("control.variable=users requires a user_centric phase"),
            "{err}"
        );
    }

    /// `ramp_adaptive.rs:319-321` refuses the controller on any phase excluded
    /// from results — a warmup phase. A warmup phase contributes nothing to
    /// the SLA window, so the controller would steer the run toward a target
    /// no result reflects.
    #[test]
    fn adaptive_scale_refused_on_warmup_phase() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        let err = validate(&cfg(v)).expect_err("warmup phase").to_string();
        assert!(
            err.contains("adaptive_scale is supported only on profiling phases"),
            "{err}"
        );
    }

    /// `ramp_adaptive.rs:269-271` caps a `prefill_concurrency` maximum at the
    /// session concurrency; the oracle does the same in
    /// `_validate_adaptive_control_bounds`. Above the cap the controller asks
    /// for more prefill slots than the phase admits, so every step saturates
    /// and the run never converges.
    #[test]
    fn adaptive_scale_prefill_maximum_above_concurrency_rejected() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "poisson", "rate": 5.0, "concurrency": 8, "prefill_concurrency": 2,
             "adaptive_scale": adaptive_scale_json("prefill_concurrency", 1)}
        ]);
        // The shared helper authors maximum 64, above the cap of 8.
        let err = validate(&cfg(v))
            .expect_err("prefill maximum above concurrency")
            .to_string();
        assert!(
            err.contains("prefill_concurrency control.max")
                && err.contains("must be <= concurrency (8)"),
            "{err}"
        );
    }

    /// `sla.rs:440-444` refuses an empty SLA filter set, and the oracle does
    /// the same in `_validate_adaptive_scale_required_fields`. Without a
    /// filter the controller has no pass/fail signal, so it can never step.
    #[test]
    fn adaptive_scale_requires_sla_filters() {
        let mut adaptive = adaptive_scale_json("concurrency", 1);
        adaptive["sla_filters"] = json!([]);
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive}
        ]);
        let err = validate(&cfg(v))
            .expect_err("empty sla filters")
            .to_string();
        assert!(
            err.contains("adaptive_scale requires phase-level sla filters"),
            "{err}"
        );
    }

    #[test]
    fn adaptive_scale_sla_filter_validation_is_wired_before_execution() {
        for (filter, expected) in [
            (
                json!({"metric_tag": "goodput", "stat": "avg", "op": "ge", "threshold": 1}),
                "quality goodput SLA requires",
            ),
            (
                json!({"metric_tag": "typo", "stat": "p99", "op": "le", "threshold": 1}),
                "got \"typo\"",
            ),
            (
                json!({"metric_tag": "ttft", "stat": "p98", "op": "le", "threshold": 1}),
                "unsupported adaptive SLA statistic",
            ),
            (
                json!({"metric_tag": "ttft", "stat": "p99", "op": "eq", "threshold": 1}),
                "unsupported adaptive SLA operator",
            ),
            (
                json!({"metric_tag": "throughput", "stat": "p99", "op": "ge", "threshold": 1}),
                "unsupported throughput SLA statistic",
            ),
        ] {
            let mut value = valid_value();
            value["phases"][0]["duration"] = json!(30.0);
            value["phases"][0]["adaptive_scale"] = adaptive_scale_json("concurrency", 1);
            value["phases"][0]["adaptive_scale"]["sla_filters"] = json!([filter]);
            let error = validate(&cfg(value)).expect_err("invalid SLA must fail authoring");
            assert!(error.to_string().contains(expected), "{error}");
        }
        let mut value = valid_value();
        value["phases"][0]["duration"] = json!(30.0);
        value["phases"][0]["adaptive_scale"] = adaptive_scale_json("concurrency", 1);
        value["phases"][0]["adaptive_scale"]["sla_filters"]
            .as_array_mut()
            .unwrap()
            .push(json!({"metric_tag": "goodput", "stat": "avg", "op": "ge", "threshold": 1}));
        validate(&cfg(value)).expect("goodput with a latency quality filter is supported");
    }

    /// The bounds helper must read the *effective* concurrency target
    /// (`PhaseSpec::concurrency`), which includes the optional `user_centric`
    /// cap. The oracle's `_concurrency_min_exceeds_target` does the same; the
    /// old narrower helper admitted `control.min` 16 against a cap of 8, and
    /// the controller would start above the phase's own session cap.
    #[test]
    fn adaptive_scale_concurrency_min_uses_effective_target() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "user_centric", "rate": 5.0, "users": 4, "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 16)}
        ]);
        let err = validate(&cfg(v))
            .expect_err("min above user-centric cap")
            .to_string();
        assert!(
            err.contains("control.min (16) must be <= concurrency (8)"),
            "{err}"
        );
    }

    /// Deliberate native/oracle parity gap: the oracle accepts `request_rate`
    /// on a `user_centric` phase (its phase inherits a rate-bearing phase),
    /// while the native runtime excludes it at `ramp_adaptive.rs:274-282`.
    /// The static surface must not pick a side, so this combination stays
    /// accepted here — and `users` control stays legal on the same phase.
    #[test]
    fn adaptive_scale_request_rate_on_user_centric_is_deferred() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "user_centric", "rate": 5.0, "users": 4, "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("request_rate", 1)}
        ]);
        validate(&cfg(v.clone())).expect("deferred parity gap must stay accepted statically");

        v["phases"][0]["adaptive_scale"] = adaptive_scale_json("users", 1);
        validate(&cfg(v)).expect("users control is legal on user_centric");
    }

    /// Pins the deliberate divergence: the local runtime admits concurrency
    /// control on `user_centric` while the distributed issuer refuses it, so
    /// static admission picks neither side.
    #[test]
    fn adaptive_scale_concurrency_on_user_centric_is_admitted() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 100, "duration": 30.0,
             "type": "user_centric", "rate": 5.0, "users": 4, "concurrency": 80,
             "adaptive_scale": adaptive_scale_json("concurrency", 1)}
        ]);
        validate(&cfg(v)).expect("local runtime admits concurrency control on user_centric");
    }

    /// Scheduled execution needs an authored prefill pool, while graph
    /// execution seeds an omitted cap from the adaptive minimum.
    #[test]
    fn adaptive_scale_prefill_target_requirement_depends_on_workload() {
        let phase = |prefill: Option<u32>| {
            let mut phase = json!({
                "name": "profiling", "kind": "profiling", "exclude_from_results": false,
                "seamless": false, "requests": 100, "duration": 30.0,
                "type": "poisson", "rate": 5.0, "concurrency": 8,
                "adaptive_scale": adaptive_scale_json("prefill_concurrency", 1)
            });
            phase["adaptive_scale"]["maximum"] = json!(8);
            if let Some(prefill) = prefill {
                phase["prefill_concurrency"] = json!(prefill);
            }
            phase
        };
        let mut scheduled = valid_value();
        scheduled["phases"] = json!([phase(None)]);
        let err = validate(&cfg(scheduled))
            .expect_err("scheduled route requires an authored prefill cap")
            .to_string();
        assert!(
            err.contains("adaptive_scale prefill_concurrency requires prefill_concurrency"),
            "{err}"
        );

        let mut scheduled = valid_value();
        scheduled["phases"] = json!([phase(Some(2))]);
        validate(&cfg(scheduled)).expect("authored scheduled prefill cap admitted");

        let mut graph = valid_value();
        graph["datasets"] = json!([{
            "type": "file", "format": "dag_jsonl", "path": "/trace.json",
            "sampling": "sequential", "options": {}
        }]);
        graph["phases"] = json!([phase(None)]);
        validate(&cfg(graph)).expect("graph seeds an omitted prefill cap from the minimum");
    }

    /// Static admission applies the oracle/distributed floor on every route,
    /// including scheduled local phases whose integer actuator normalized zero.
    #[test]
    fn adaptive_scale_minimum_floor_matches_the_engine() {
        for (variable, minimum, admitted) in [
            ("concurrency", 0, false),
            ("concurrency", 1, true),
            ("prefill_concurrency", 0, false),
            ("prefill_concurrency", 1, true),
            ("users", 0, false),
            ("users", 1, true),
            ("request_rate", 0, false),
            ("request_rate", 1, true),
        ] {
            let mut value = valid_value();
            value["phases"][0]["duration"] = json!(30.0);
            value["phases"][0]["concurrency"] = json!(8);
            if variable == "prefill_concurrency" {
                value["phases"][0]["prefill_concurrency"] = json!(2);
            } else if variable == "request_rate" {
                value["phases"][0]["type"] = json!("poisson");
                value["phases"][0]["rate"] = json!(5.0);
            } else if variable == "users" {
                value["phases"][0]["type"] = json!("user_centric");
                value["phases"][0]["users"] = json!(4);
                value["phases"][0]["rate"] = json!(5.0);
            }
            value["phases"][0]["adaptive_scale"] = adaptive_scale_json(variable, minimum);
            value["phases"][0]["adaptive_scale"]["maximum"] = json!(8);
            let result = validate(&cfg(value));
            if admitted {
                result.unwrap_or_else(|error| panic!("{variable} min {minimum}: {error}"));
            } else {
                let error = result
                    .expect_err("floor below the engine minimum")
                    .to_string();
                assert!(error.contains("minimum must be"), "{variable}: {error}");
            }
        }
    }

    #[test]
    fn seamless_on_first_phase_rejected() {
        let mut v = valid_value();
        v["phases"][0]["seamless"] = json!(true);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("seamless"), "{err}");
    }

    /// oracle `_validate_phase_constraints`
    /// (pinned ai-dynamo/aiperf @ 62510dc2b): an explicitly
    /// authored `exclude_from_results` that disagrees with the phase kind is
    /// rejected — warmup is always excluded, profiling always included — while
    /// an unauthored one is silently coerced. The CLI's Config-v2 phase
    /// conversion owns the authored half of that rule; the wire carries only
    /// the resolved bool, so the engine enforces the oracle's post-coercion
    /// invariant here for protocol-v2 producers that bypass the CLI.
    #[test]
    fn exclude_from_results_must_match_phase_kind() {
        let mut v = valid_value();
        v["phases"][0]["exclude_from_results"] = json!(true);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("exclude_from_results must be false for kind 'profiling'"),
            "{err}"
        );

        // Canonical-name inference resolves the role when kind is omitted.
        let mut v = valid_value();
        let phase = v["phases"][0].as_object_mut().unwrap();
        phase.remove("kind");
        phase.insert("exclude_from_results".to_owned(), json!(true));
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("exclude_from_results must be false for kind 'profiling'"),
            "{err}"
        );

        // A warmup that claims inclusion is rejected the same way.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("exclude_from_results must be true for kind 'warmup'"),
            "{err}"
        );

        // Agreement passes, and a kindless non-canonical name keeps its
        // authored value (native accepts kindless phases; the oracle rejects
        // them outright — a recorded divergence).
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("warmup excluded + profiling included is valid");

        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "phase-a", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("kindless non-canonical phases keep their authored value");
    }

    /// oracle `_validate_phase_constraints`
    /// (pinned ai-dynamo/aiperf @ 62510dc2b): the canonical
    /// names `warmup` and `profiling` are reserved for phases of that kind —
    /// the name match is exact and case-sensitive (Python `in` on a str set),
    /// and the check runs against the post-inference kind, so a canonical
    /// name carrying an explicit mismatching kind is rejected outright.
    #[test]
    fn reserved_phase_names_reject_mismatched_kind() {
        // Self-consistent apart from the name/kind mismatch, so only the
        // reserved-name rule can fire.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase name 'warmup' is reserved for kind 'warmup'; got kind 'profiling'."
            ),
            "{err}"
        );

        // The reverse mismatch reports the reserved error too: the rule runs
        // ahead of the cross-phase profiling-required check, matching the
        // oracle's precedence (phase-construction validators run before the
        // config-level model validators).
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "profiling", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase name 'profiling' is reserved for kind 'profiling'; got kind 'warmup'."
            ),
            "{err}"
        );
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// reserved name-kind rule is a phase-construction validator that binds
    /// while the `phases` list decodes, ahead of the config-level
    /// duplicate-name validator. A both-faulty config — a duplicated phase
    /// name that is also a reserved name/kind mismatch — must surface the
    /// reserved-name error, not the duplicate-name error.
    #[test]
    fn reserved_phase_name_error_precedes_duplicate_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "warmup", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase name 'warmup' is reserved for kind 'warmup'; got kind 'profiling'."
            ),
            "{err}"
        );
        assert!(!err.contains("duplicate phase name"), "{err}");
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// exclude_from_results-vs-kind rule is a phase-construction validator
    /// that binds while the `phases` list decodes, ahead of the config-level
    /// duplicate-name validator. A both-faulty config — a duplicated phase
    /// name on phases whose `exclude_from_results` contradicts their kind —
    /// must surface the exclude_from_results error, not the duplicate-name
    /// error.
    #[test]
    fn exclude_from_results_error_precedes_duplicate_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase 'phase-a': exclude_from_results must be false for kind 'profiling'"
            ),
            "{err}"
        );
        assert!(!err.contains("duplicate phase name"), "{err}");
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// stop-condition rule is a phase-construction validator
    /// that binds while the `phases` list decodes, ahead of the config-level
    /// duplicate-name validator. A both-faulty config — a duplicated phase
    /// name on phases that also declare no stop condition — must surface the
    /// stop-condition error, not the duplicate-name error.
    #[test]
    fn stop_condition_error_precedes_duplicate_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "type": "concurrency", "concurrency": 1},
            {"name": "warmup", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase 'warmup': at least one of 'requests', 'duration', or \
                 'sessions' must be specified"
            ),
            "{err}"
        );
        assert!(!err.contains("duplicate phase name"), "{err}");
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// grace-period rule is a phase-construction validator
    /// that binds while the `phases` list decodes, ahead of the config-level
    /// duplicate-name validator. A both-faulty config — a duplicated phase
    /// name on phases that also set `grace_period` without `duration` — must
    /// surface the grace-period error, not the duplicate-name error.
    #[test]
    fn grace_period_error_precedes_duplicate_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1,
             "grace_period": 30.0},
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1,
             "grace_period": 30.0}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("Phase 'phase-a': grace_period requires duration to be set"),
            "{err}"
        );
        assert!(!err.contains("duplicate phase name"), "{err}");
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// prefill-within-concurrency rule is a phase-construction validator
    /// that binds while the `phases` list decodes, ahead of the config-level
    /// duplicate-name validator. A both-faulty config — a duplicated phase
    /// name on phases whose `prefill_concurrency` exceeds their `concurrency`
    /// — must surface the prefill error, not the duplicate-name error.
    #[test]
    fn prefill_concurrency_error_precedes_duplicate_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1,
             "prefill_concurrency": 2},
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1,
             "prefill_concurrency": 2}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("Phase 'phase-a': prefill_concurrency (2) cannot exceed concurrency (1)"),
            "{err}"
        );
        assert!(!err.contains("duplicate phase name"), "{err}");
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// adaptive-scale bounds rule is a phase-construction validator (on
    /// AdaptiveScalePhaseMixin, inherited by every phase model via
    /// BasePhaseConfig) that binds while the `phases` list decodes, ahead of
    /// the config-level duplicate-name validator. A both-faulty config — a
    /// duplicated phase name on phases whose `adaptive_scale` control minimum
    /// exceeds their concurrency target —
    /// must surface the adaptive-scale error, not the duplicate-name error.
    #[test]
    fn adaptive_scale_error_precedes_duplicate_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 16)},
            {"name": "phase-a", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 16)}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase 'phase-a': adaptive_scale control.min (16) must be <= \
                 concurrency (8)"
            ),
            "{err}"
        );
        assert!(!err.contains("duplicate phase name"), "{err}");
    }

    /// oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): the
    /// adaptive-scale bounds rule binds as an inherited mixin `mode="after"`
    /// validator (on AdaptiveScalePhaseMixin, inherited by every phase model
    /// via BasePhaseConfig), and pydantic runs it ahead of
    /// `_validate_phase_constraints` on the same phase instance. Both the
    /// reserved name-kind rule and the exclude_from_results-vs-kind rule
    /// therefore yield to the adaptive-scale error on a both-faulty phase
    /// (probed empirically).
    #[test]
    fn adaptive_scale_error_precedes_reserved_phase_name() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 16)}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase 'warmup': adaptive_scale control.min (16) must be <= \
                 concurrency (8)"
            ),
            "{err}"
        );
        assert!(!err.contains("reserved for kind"), "{err}");
    }

    /// See `adaptive_scale_error_precedes_reserved_phase_name` for the oracle
    /// ordering preamble.
    #[test]
    fn adaptive_scale_error_precedes_exclude_from_results_mismatch() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "kind": "warmup", "exclude_from_results": false,
             "seamless": false, "duration": 30.0,
             "type": "concurrency", "concurrency": 8,
             "adaptive_scale": adaptive_scale_json("concurrency", 16)},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains(
                "Phase 'warmup': adaptive_scale control.min (16) must be <= \
                 concurrency (8)"
            ),
            "{err}"
        );
        assert!(!err.contains("exclude_from_results"), "{err}");
    }

    /// The reserved set is exact and case-sensitive: matching (or inferred)
    /// kinds and non-canonical — including case-variant — names are accepted.
    #[test]
    fn reserved_phase_names_accept_matching_kinds_and_noncanonical_names() {
        // Canonical names with agreeing or inferred kinds pass.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "warmup", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("a kindless canonical name infers its reserved kind");

        // A case-variant name is not in the reserved set; with an explicit
        // kind it is an ordinary named phase.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "Warmup", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("case-variant names are not reserved");

        // A non-canonical name may carry either kind.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "prewarm", "kind": "warmup", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("non-canonical names accept either kind");
    }

    /// Safe contract for kindless non-canonical phases. The oracle rejects every
    /// one ("kind is required for non-canonical phase names"); native keeps one
    /// narrow extension -- a kindless phase excluded from results is warmup (the
    /// distributed `warmup, profiling, recovery` phase-base shape) -- but a
    /// kindless phase that is NOT excluded would silently execute AND be
    /// measured as profiling without the scenario's timing or locks, and
    /// contribute to results under a name no reader recognises as profiling.
    /// Admission must refuse it with migration guidance instead.
    #[test]
    fn a_kindless_measured_noncanonical_phase_is_refused_with_migration_guidance() {
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "main", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "extra", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v))
            .expect_err("a kindless measured phase must not silently run as profiling")
            .to_string();
        assert!(err.contains("'extra'"), "{err}");
        assert!(
            err.contains("kind") && (err.contains("profiling") || err.contains("warmup")),
            "the refusal must tell the author to set kind: {err}"
        );

        // The documented extension stays: a kindless EXCLUDED phase is warmup.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "recovery", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1},
            {"name": "main", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("a kindless excluded phase remains the warmup shape");
    }

    /// Profiling-role resolution matches the oracle's
    /// `infer_legacy_phase_kind` — an explicit kind
    /// wins; otherwise only the exact, case-sensitive canonical name
    /// `profiling` infers the role. A case-variant name with no kind stays
    /// kindless (native accepts kindless phases where the oracle rejects them
    /// — a recorded divergence), so it neither satisfies the profiling-phase
    /// requirement nor admits profiling-only fields.
    #[test]
    fn profiling_role_resolution_is_exact_and_case_sensitive() {
        // A lone case-variant kindless phase is not a profiling phase.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "Profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("a 'profiling' phase is required"), "{err}");

        // Profiling-only fields reject on the same kindless case-variant phase.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "PROFILING", "exclude_from_results": true,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1,
             "failed_request_threshold": 0.5},
            {"name": "main", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("failed_request_threshold is profiling-only"),
            "{err}"
        );

        // An explicit kind wins regardless of name case.
        let mut v = valid_value();
        v["phases"] = json!([
            {"name": "Profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "concurrency", "concurrency": 1}
        ]);
        validate(&cfg(v)).expect("an explicit kind wins regardless of name case");
    }

    /// oracle `_validate_phase_constraints`: a grace
    /// period is a drain window on a duration-bounded phase, so it requires
    /// `duration` to be set. The CLI's phase conversion rejects the
    /// combination at authoring; this is the engine-layer rule for wire
    /// producers that bypass it.
    #[test]
    fn grace_period_requires_duration() {
        let mut v = valid_value();
        v["phases"][0]["grace_period"] = json!(30.0);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("grace_period requires duration"), "{err}");

        let mut v = valid_value();
        v["phases"][0]["grace_period"] = json!(30.0);
        v["phases"][0]["duration"] = json!(60.0);
        validate(&cfg(v)).expect("grace_period with duration is valid");
    }

    #[test]
    fn prefill_without_streaming_rejected() {
        let mut v = valid_value();
        v["endpoint"]["streaming"] = json!(false);
        v["phases"][0]["prefill_concurrency"] = json!(4);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("streaming"), "{err}");
    }

    #[test]
    fn prefill_above_phase_concurrency_rejected() {
        let mut v = valid_value();
        v["endpoint"]["streaming"] = json!(true);
        v["phases"][0]["concurrency"] = json!(1);
        v["phases"][0]["prefill_concurrency"] = json!(2);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("prefill_concurrency"), "{err}");
    }

    #[test]
    fn failed_request_threshold_on_warmup_rejected() {
        let mut v = valid_value();
        let mut warmup = v["phases"][0].clone();
        warmup["name"] = json!("warmup");
        warmup["kind"] = json!("warmup");
        warmup["exclude_from_results"] = json!(true);
        warmup["failed_request_threshold"] = json!(0.1);
        v["phases"].as_array_mut().unwrap().insert(0, warmup);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("failed_request_threshold"), "{err}");
    }

    #[test]
    fn empty_endpoint_profile_key_rejected() {
        let mut v = valid_value();
        v["endpoint_profiles"] = json!({"  ": {}});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("non-empty"), "{err}");
    }

    #[test]
    fn default_endpoint_profile_key_rejected() {
        let mut v = valid_value();
        v["endpoint_profiles"] = json!({"default": {}});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("default"), "{err}");
    }

    // ---- validate_agent ----------------------------------------------------

    /// A minimal valid agent run: the echo preset over one `agent_tasks`
    /// dataset under one concurrency phase.
    fn agent_value() -> serde_json::Value {
        let mut value = valid_value();
        value["models"] = json!({"strategy": "round_robin", "items": [{"name": "m"}]});
        value["agent"] = json!({"environment": {"kind": "none", "allow_docker": false}, "trajectory": "off", "delegation": null,
            "kind": "native",
            "preset": "echo",
            "limits": {"model_calls": 4},
            "sampling": {"temperature": 0.0, "max_output_tokens": 64}
        });
        value["datasets"] = json!([
            {"type": "agent_tasks", "source": {"instructions": "/tmp/tasks.jsonl"}}
        ]);
        value
    }

    #[test]
    fn a_minimal_agent_run_validates() {
        validate(&cfg(agent_value())).expect("the minimal agent run is valid");
    }

    #[test]
    fn agent_prefill_ramp_refusal_precedes_the_native_target_backstop() {
        for target in [None, Some(1)] {
            let mut value = agent_value();
            value["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
            if let Some(target) = target {
                value["phases"][0]["prefill_concurrency"] = json!(target);
            }
            let error = validate(&cfg(value)).expect_err("agent phases never admit prefill ramps");
            assert!(
                error.to_string().contains("agent phases refuse prefill"),
                "{error}"
            );
        }
    }

    /// The config-local refusal list: each case mutates the
    /// minimal agent run once and must be refused with a message naming the
    /// refused field.
    #[test]
    fn agent_runs_refuse_each_unsupported_combination_by_name() {
        type Mutation = fn(&mut serde_json::Value);
        let cases: &[(&str, Mutation, &str)] = &[
            (
                "external kind",
                |v| v["agent"]["kind"] = json!("external"),
                "agent.kind: external",
            ),
            (
                "accuracy selector",
                |v| {
                    v["accuracy"] = json!({"benchmark": "mmlu", "verbose": false});
                },
                "agent and accuracy",
            ),
            (
                "no models",
                |v| {
                    v.as_object_mut().unwrap().remove("models");
                },
                "requires cfg.models",
            ),
            (
                "endpoint profiles",
                |v| {
                    v["endpoint_profiles"] = json!({"b": {"urls": ["http://localhost:9000"]}});
                },
                "endpoint_profiles",
            ),
            (
                "two datasets",
                |v| {
                    let task = v["datasets"][0].clone();
                    v["datasets"] = json!([task.clone(), task]);
                },
                "exactly one dataset of type: agent_tasks",
            ),
            (
                "fixed_schedule",
                |v| {
                    v["phases"][0] = json!({"auto_offset": true,
                        "name": "profiling",
                        "kind": "profiling",
                        "exclude_from_results": false,
                        "seamless": false,
                        "type": "fixed_schedule"
                    })
                },
                "fixed_schedule",
            ),
            (
                "warmup role",
                |v| {
                    let mut warmup = v["phases"][0].clone();
                    warmup["name"] = json!("warmup");
                    warmup["kind"] = json!("warmup");
                    warmup["exclude_from_results"] = json!(true);
                    let profiling = v["phases"][0].clone();
                    v["phases"] = json!([warmup, profiling]);
                },
                "agent phases refuse the warmup role",
            ),
            (
                "dataset-sized session stop",
                |v| {
                    v["phases"][0]["sessions"] = json!("all");
                    let phase = v["phases"][0].as_object_mut().unwrap();
                    phase.remove("requests");
                    phase.remove("duration");
                },
                "agent phases refuse sessions: all",
            ),
            (
                "prefill_concurrency",
                |v| {
                    v["phases"][0]["prefill_concurrency"] = json!(2);
                },
                "prefill_concurrency",
            ),
            (
                "prefill_ramp",
                |v| {
                    v["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
                },
                "agent phases refuse prefill",
            ),
            (
                "adaptive_scale",
                |v| {
                    v["phases"][0]["duration"] = json!(60.0);
                    v["phases"][0]["adaptive_scale"] = json!({
                        "control_variable": "concurrency",
                        "minimum": 1, "maximum": 64,
                        "assessment_period_seconds": 10.0,
                        "sustain_duration_seconds": 5.0,
                        "min_completed_requests": 100,
                        "strategy_type": "sla",
                        "step_policy": "linear",
                        "base_step": 1,
                        "max_step_multiplier": 4,
                        "step_percent": 10.0,
                        "sla_filters": [
                            {"metric_tag": "request_latency", "stat": "p99",
                             "op": "le", "threshold": 1000.0}
                        ]
                    });
                },
                "agent phases refuse adaptive_scale",
            ),
            (
                "cancellation",
                |v| {
                    v["phases"][0]["cancellation"] = json!({"rate": 100.0, "delay": 0.0});
                },
                "agent phases refuse cancellation",
            ),
            (
                "independent worker groups",
                |v| {
                    v["runtime"] = json!({"workers": null, "workers_min": null, "worker_groups": 2, "ui": "none", "dispatch": "independent"});
                },
                "distributed agent runs require runtime.dispatch: centralized",
            ),
            (
                "default centralized worker groups with model-call request bound",
                |v| {
                    v["runtime"] = json!({"workers": null, "workers_min": null, "worker_groups": 2, "ui": "none"});
                },
                "requests count model calls, not session credits",
            ),
            (
                "dry-run transport",
                |v| v["transport"] = json!({"type": "dry_run"}),
                "dry-run",
            ),
            (
                "zero model calls",
                |v| v["agent"]["limits"]["model_calls"] = json!(0),
                "model_calls",
            ),
            (
                "docker without opt-in",
                |v| {
                    v["agent"]["preset"] = json!("aiperf-shell-v1");
                    v["agent"]["environment"] =
                        json!({"kind": "docker", "allow_docker": false, "image": "alpine:3.20"});
                },
                "allow_docker: true",
            ),
            (
                "docker without image",
                |v| {
                    v["agent"]["preset"] = json!("aiperf-shell-v1");
                    v["agent"]["environment"] = json!({"kind": "docker", "allow_docker": true});
                },
                "requires an image",
            ),
            (
                "docker with a relative workdir",
                |v| {
                    v["agent"]["preset"] = json!("aiperf-shell-v1");
                    v["agent"]["environment"] = json!({
                        "kind": "docker", "allow_docker": true, "image": "alpine:3.20",
                        "workdir": "testbed"
                    });
                },
                "workdir must be an absolute path",
            ),
            (
                "docker with the echo preset",
                |v| {
                    v["agent"]["environment"] =
                        json!({"kind": "docker", "allow_docker": true, "image": "alpine:3.20"});
                },
                "sandboxed preset",
            ),
            (
                "an aiperf-shell preset without a sandbox",
                |v| {
                    v["agent"]["preset"] = json!("aiperf-shell-v1");
                },
                "environment.kind: none runs only",
            ),
        ];
        for (name, mutate, expected) in cases {
            let mut value = agent_value();
            mutate(&mut value);
            let error = match serde_json::from_value::<BenchmarkConfig>(value) {
                Ok(config) => validate(&config)
                    .expect_err(&format!("{name}: must be refused"))
                    .to_string(),
                Err(error) => panic!("{name}: the case must decode: {error}"),
            };
            assert!(error.contains(expected), "{name}: {error}");
        }
    }

    /// Centralized dispatch admits agent runs: per-turn cancellation and
    /// session close travel over the credit protocol to the owning worker.
    #[test]
    fn an_agent_run_admits_centralized_dispatch() {
        let mut value = agent_value();
        value["runtime"] = json!({"workers": null, "workers_min": null, "worker_groups": 1, "ui": "none", "dispatch": "centralized"});
        validate(&cfg(value)).expect("centralized dispatch runs agent sessions");
    }

    /// An `agent_tasks` dataset without the `agent:` selector is refused.
    #[test]
    fn agent_tasks_without_the_agent_block_is_refused() {
        let mut value = agent_value();
        value.as_object_mut().unwrap().remove("agent");
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(error.contains("require the agent: block"), "{error}");
    }

    // ---- validate_models ---------------------------------------------------

    #[test]
    fn models_reject_empty_items_and_empty_names() {
        // Oracle model config: items is min_length=1, name is
        // min_length=1. The `model: <name>` envelope shorthand lowers to one
        // item, so the name rule covers both spellings.
        let mut v = valid_value();
        v["models"] = json!({"strategy": "round_robin", "items": []});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("models.items must contain at least one"),
            "{err}"
        );

        let mut v = valid_value();
        v["models"] = json!({"strategy": "round_robin", "items": [{"name": ""}]});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("models.items[0].name must not be empty"),
            "{err}"
        );

        let mut v = valid_value();
        v["models"] = json!({"strategy": "round_robin", "items": [{"name": "a"}, {"name": ""}]});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("models.items[1].name must not be empty"),
            "{err}"
        );

        let mut v = valid_value();
        v["models"] = json!({"strategy": "round_robin", "items": [{"name": "a"}]});
        assert!(validate(&cfg(v)).is_ok());
    }

    // ---- validate_endpoint_urls --------------------------------------------

    #[test]
    fn endpoint_urls_enforce_the_oracle_boundaries_without_echoing_values() {
        for (url, fragment) in [
            ("  http://h", "has leading or trailing whitespace"),
            ("http://h/a b", "contains whitespace"),
            ("http://:18765", "is missing scheme or host"),
            ("ftp://host:21", "has an unsupported scheme"),
            (
                "http://host:0",
                "has a port outside the valid range 1..65535",
            ),
            ("http://host:99999", "has an invalid port"),
        ] {
            let mut v = valid_value();
            v["endpoint"]["urls"] = json!(["http://ok:1", url]);
            let err = validate(&cfg(v)).unwrap_err().to_string();
            assert!(
                err.contains("endpoint.urls[1]") && err.contains(fragment),
                "{url}: {err}"
            );
            assert!(!err.contains(url), "value echoed: {err}");
        }
        // A credential-bearing URL must never leak into the diagnostic.
        let secret = "http://user:sk-SECRET@host:99999";
        let mut v = valid_value();
        v["endpoint"]["urls"] = json!([secret]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(!err.contains("sk-SECRET"), "secret echoed: {err}");

        // Valid controls: the native network scheme set.
        for urls in [
            json!(["http://localhost:8000"]),
            json!(["https://host:443/v1/chat/completions", "wss://host:8443"]),
            json!(["grpc://host:8000"]),
        ] {
            let mut v = valid_value();
            v["endpoint"]["urls"] = urls;
            assert!(validate(&cfg(v)).is_ok());
        }
        // The analytic dry_run transport never dials an endpoint, so it also
        // authors no URL.
        let mut v = valid_value();
        v["endpoint"]["urls"] = json!([]);
        v["transport"] = json!({"type": "dry_run"});
        assert!(validate(&cfg(v)).is_ok());

        // A network transport cannot author an empty URL list
        // (oracle: urls is min_length=1).
        let mut v = valid_value();
        v["endpoint"]["urls"] = json!([]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("endpoint.urls must contain at least one URL"),
            "{err}"
        );
    }

    #[test]
    fn template_nonstring_payload_template_rejected_without_changing_raw_policy() {
        for (value, kind) in [
            (json!(42), "number"),
            (json!(false), "boolean"),
            (serde_json::Value::Null, "null"),
            (json!([]), "array"),
            (json!({"secret": "never echo"}), "object"),
        ] {
            for template in [None, Some(r#"{"prompt":"fixture"}"#)] {
                let mut v = valid_value();
                v["endpoint"]["type"] = json!("template");
                if let Some(template) = template {
                    v["endpoint"]["template"] = json!(template);
                }
                v["endpoint"]["extra"] = json!({"payload_template": value});
                let error = validate(&cfg(v.clone())).unwrap_err().to_string();
                assert!(
                    error.contains("payload_template must be a string"),
                    "{error}"
                );
                assert!(error.contains(&format!("got {kind};")), "{error}");
                assert!(!error.contains("never echo"), "{error}");
                v["endpoint"]["type"] = json!("raw");
                assert!(validate(&cfg(v)).is_ok());
            }
        }
        for template in ["42", "nv-embedqa", r#"{"prompt":"fixture"}"#] {
            let mut v = valid_value();
            v["endpoint"]["type"] = json!("template");
            v["endpoint"]["extra"] = json!({"payload_template": template});
            assert!(validate(&cfg(v)).is_ok());
        }
    }

    #[test]
    fn template_nonstring_response_field_rejected_without_changing_raw_policy() {
        for value in [
            json!(42),
            json!(false),
            serde_json::Value::Null,
            json!([]),
            json!({"secret": "never echo"}),
        ] {
            let mut v = valid_value();
            v["endpoint"]["type"] = json!("template");
            v["endpoint"]["extra"] = json!({"response_field": value});
            let error = validate(&cfg(v.clone())).unwrap_err().to_string();
            assert!(error.contains("response_field must be a string"), "{error}");
            assert!(!error.contains("never echo"), "{error}");
            v["endpoint"]["type"] = json!("raw");
            assert!(validate(&cfg(v)).is_ok());
        }
        for selector in ["text", "nested.answer", "invalid["] {
            let mut v = valid_value();
            v["endpoint"]["type"] = json!("template");
            v["endpoint"]["extra"] = json!({"response_field": selector});
            assert!(validate(&cfg(v)).is_ok());
        }
    }

    // ---- validate_slo_metrics ------------------------------------------------

    #[test]
    fn unknown_slo_metric_names_are_rejected_with_the_catalog_listing() {
        let mut v = valid_value();
        v["metrics"] = json!({"slos": {"not_a_real_metric": 100}});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("Unknown SLO metric(s): ['not_a_real_metric']"),
            "{err}"
        );
        assert!(
            err.contains("Known tags:") && err.contains("time_to_first_token"),
            "the message must list the registered tags: {err}"
        );
    }

    #[test]
    fn aggregate_slo_metrics_are_rejected() {
        // `benchmark_duration` is a catalog tag, so a bare registry-membership
        // check admits it; the runtime's `resolve_slos` refuses it because it
        // yields no per-request value.
        let mut v = valid_value();
        v["metrics"] = json!({"slos": {"benchmark_duration": 5000}});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("benchmark_duration") && err.contains("one value per request"),
            "{err}"
        );
    }

    #[test]
    fn per_request_slo_metrics_validate() {
        let mut v = valid_value();
        v["metrics"] = json!({"slos": {"time_to_first_token": 100, "request_latency": 500}});
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn non_numeric_slo_values_are_rejected_by_name() {
        // The oracle types `SLOsConfig` as `dict[str, float]`; a string such as
        // `"100ms"` must be refused rather than silently defaulting the whole
        // metrics policy at execution time.
        let mut v = valid_value();
        v["metrics"] = json!({"slos": {"time_to_first_token": "100ms"}});
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("time_to_first_token"), "{err}");
        assert!(err.contains("must be a number"), "{err}");
        assert!(err.contains("got string"), "{err}");
    }

    #[test]
    fn every_non_numeric_slo_value_kind_is_rejected() {
        for (value, kind) in [
            (json!(null), "null"),
            (json!(true), "boolean"),
            (json!([100]), "array"),
            (json!({"ms": 100}), "object"),
        ] {
            let mut v = valid_value();
            v["metrics"] = json!({"slos": {"time_to_first_token": value}});
            let err = validate(&cfg(v)).unwrap_err().to_string();
            assert!(
                err.contains("time_to_first_token")
                    && err.contains("must be a number")
                    && err.contains(&format!("got {kind}")),
                "{err}"
            );
        }
    }

    // ---- validate_steady_state_fraction --------------------------------------

    #[test]
    fn steady_state_fraction_outside_unit_interval_is_rejected() {
        // The wire/config path must refuse a fraction outside (0, 1]
        // rather than letting the runtime silently substitute the default. The
        // refusal echoes the resolved value so a templated or env-substituted
        // fraction is identifiable.
        for fraction in [0.0_f64, -0.5, 1.5, 2.0, 1.0000001] {
            let mut v = valid_value();
            v["metrics"] = json!({
                "slos": {},
                "steady_state": {"enabled": true, "fraction": fraction}
            });
            let err = validate(&cfg(v)).unwrap_err().to_string();
            assert!(
                err.contains("benchmark.metrics.steadyState.fraction")
                    && err.contains("(0, 1]")
                    && err.contains(&format!("got {fraction}")),
                "fraction {fraction} must be refused by name and echoed: {err}"
            );
        }
    }

    #[test]
    fn steady_state_fraction_non_finite_is_rejected() {
        // No end-to-end path can deliver a non-finite fraction to this
        // validator: the protocol-v2 wire is JSON, whose decoder rejects a
        // non-finite literal (`1e400`), and the config-file path refuses
        // non-finite scalars with "Config-v2 numbers must be finite" before
        // lowering. Author a valid config, then set the typed field directly
        // and confirm the `is_finite` arm still refuses it: this pins the arm
        // as a guard rather than exercising a reachable input.
        for fraction in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut v = valid_value();
            v["metrics"] = json!({
                "slos": {},
                "steady_state": {"enabled": true, "fraction": 0.8}
            });
            let mut config = cfg(v);
            config
                .metrics
                .as_mut()
                .expect("the fixture authors metrics")
                .steady_state
                .as_mut()
                .expect("the fixture authors metrics.steady_state")
                .fraction = Some(fraction);
            let err = validate(&config).unwrap_err().to_string();
            assert!(
                err.contains("benchmark.metrics.steadyState.fraction") && err.contains("(0, 1]"),
                "fraction {fraction} must be refused by name: {err}"
            );
        }
    }

    #[test]
    fn steady_state_fraction_in_range_and_absent_validate() {
        for fraction in [json!(0.1), json!(0.8), json!(1.0)] {
            let mut v = valid_value();
            v["metrics"] = json!({
                "slos": {},
                "steady_state": {"enabled": true, "fraction": fraction}
            });
            assert!(
                validate(&cfg(v)).is_ok(),
                "fraction {fraction} must validate"
            );
        }
        // Absent fraction selects the native default and is accepted.
        let mut v = valid_value();
        v["metrics"] = json!({"slos": {}, "steady_state": {"enabled": true}});
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn fixed_schedule_sampler_acceptance_is_registry_owned() {
        let mut v = valid_value();
        v["datasets"] = json!([
            {"type": "file", "sampling": "random", "options": {}, "path": "/tmp/t.jsonl"}
        ]);
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "fixed_schedule", "auto_offset": true}
        ]);
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn fixed_schedule_ok_with_sequential_sampling() {
        let mut v = valid_value();
        v["datasets"] = json!([
            {"type": "file", "sampling": "sequential", "options": {}, "path": "/tmp/t.jsonl"}
        ]);
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 1, "type": "fixed_schedule", "auto_offset": true}
        ]);
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn user_centric_format_acceptance_is_registry_owned() {
        let mut v = valid_value();
        v["datasets"] = json!([
            {"type": "file", "format": "single_turn", "sampling": "sequential",
             "options": {}, "path": "/tmp/t.jsonl"}
        ]);
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 4, "type": "user_centric", "rate": 1.0, "users": 4}
        ]);
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn user_centric_ok_with_multi_turn_dataset() {
        let mut v = valid_value();
        v["datasets"] = json!([
            {"type": "file", "format": "multi_turn", "sampling": "sequential",
             "options": {}, "path": "/tmp/t.jsonl"}
        ]);
        v["phases"] = json!([
            {"name": "profiling", "kind": "profiling", "exclude_from_results": false,
             "seamless": false, "requests": 4, "type": "user_centric", "rate": 1.0, "users": 4}
        ]);
        assert!(validate(&cfg(v)).is_ok());
    }

    fn user_centric_phase(extra: serde_json::Value) -> serde_json::Value {
        let mut phase = json!({
            "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "seamless": false,
            "type": "user_centric", "rate": 1.0, "users": 4
        });
        for (key, value) in extra.as_object().expect("object") {
            phase[key] = value.clone();
        }
        phase
    }

    fn user_centric_error(extra: serde_json::Value) -> String {
        let mut v = valid_value();
        v["endpoint"]["streaming"] = json!(true);
        v["phases"] = json!([user_centric_phase(extra)]);
        validate(&cfg(v)).unwrap_err().to_string()
    }

    /// Python `UserCentricPhase.validate_user_centric_constraints` text.
    #[test]
    fn user_centric_stop_bounds_match_python_text() {
        assert_eq!(
            user_centric_error(json!({"sessions": 3})),
            "Phase 'profiling': --num-sessions (3) must be >= --num-users (4). \
             Each user needs at least one session."
        );
        assert_eq!(
            user_centric_error(json!({"requests": 3})),
            "Phase 'profiling': --request-count (3) must be >= --num-users (4). \
             Each user needs at least one request."
        );
        // Python checks sessions before requests.
        assert!(
            user_centric_error(json!({"sessions": 3, "requests": 3})).contains("--num-sessions")
        );
    }

    #[test]
    fn user_centric_full_pass_is_refused_before_numeric_session_validation() {
        assert_eq!(
            user_centric_error(json!({"sessions": "all"})),
            "Phase 'profiling': sessions: all (one full pass) is not supported for user-centric \
             phases. Set sessions to a number >= users, or use a concurrency or request-rate \
             phase for a full pass."
        );
    }

    #[test]
    fn source_paced_full_pass_is_refused_before_stream_execution() {
        let mut config = cfg(valid_value());
        config.phases = Some(vec![
            serde_json::from_value(json!({
                "name": "profiling",
                "type": "source_paced",
                "sessions": "all",
                "exclude_from_results": false,
                "seamless": false
            }))
            .expect("source-paced phase"),
        ]);
        let error = validate_phase_count_bounds(&config)
            .expect_err("source-paced full passes need a finite static corpus");
        assert!(
            error
                .to_string()
                .contains("source_paced phases require a numeric sessions bound or duration"),
            "{error}"
        );
    }

    #[test]
    fn user_centric_phase_error_precedes_parent_duplicate_name() {
        let mut value = valid_value();
        value["phases"]
            .as_array_mut()
            .expect("phases array")
            .push(user_centric_phase(
                json!({"name": "Profiling", "sessions": 3, "requests": 8}),
            ));
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert_eq!(
            error,
            "Phase 'Profiling': --num-sessions (3) must be >= --num-users (4). \
             Each user needs at least one session."
        );

        value["phases"][1]["sessions"] = json!(4);
        let error = validate(&cfg(value.clone())).unwrap_err().to_string();
        assert!(
            error.contains("duplicate phase name 'Profiling'"),
            "{error}"
        );

        value["phases"][1]["name"] = json!("load");
        assert!(validate(&cfg(value)).is_ok());
    }

    #[test]
    fn user_centric_rate_series_rejected_at_validation() {
        let err = user_centric_error(json!({
            "requests": 8,
            "rate_series": {"points": [{"time_s": 0.0, "qps": 1.0}, {"time_s": 5.0, "qps": 2.0}]}
        }));
        assert_eq!(err, "user-centric phases do not support rate_series");
    }

    #[test]
    fn user_centric_prefill_ramp_accepted_at_validation() {
        let mut v = valid_value();
        v["endpoint"]["streaming"] = json!(true);
        v["phases"] = json!([user_centric_phase(json!({
            "requests": 8,
            "prefill_concurrency": 2,
            "prefill_ramp": {"duration": 5.0, "strategy": "linear"}
        }))]);
        validate(&cfg(v)).expect("oracle-supported user-centric prefill ramp");
    }

    #[test]
    fn user_centric_prefill_ramp_requires_a_target() {
        let err = user_centric_error(json!({
            "requests": 8,
            "prefill_ramp": {"duration": 5.0, "strategy": "linear"}
        }));
        assert_eq!(
            err,
            "user-centric prefill_ramp requires prefill_concurrency"
        );
    }

    /// The orphan-ramp refusal is enforced at every execution path
    /// (`ramp_adaptive`, `graph_phase_runtime`, and the distributed
    /// `credit_activation` issuer), but static validation only covered
    /// user-centric phases — so `config validate` blessed a poisson phase that
    /// `profile` then refused at execution. The shipped `ramping` template was
    /// exactly this shape.
    #[test]
    fn rate_phase_prefill_ramp_requires_a_target() {
        let mut value = valid_value();
        value["phases"] = json!([{
            "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "seamless": false,
            "type": "poisson", "rate": 5.0, "concurrency": 8, "requests": 100,
            "prefill_ramp": {"duration": 5.0, "strategy": "linear"}
        }]);
        let err = validate(&cfg(value)).expect_err("orphan prefill ramp must be refused");
        assert_eq!(
            err.to_string(),
            "Phase 'profiling': prefill_ramp requires prefill_concurrency"
        );
    }

    #[test]
    fn fixed_schedule_prefill_ramp_is_refused_with_or_without_a_target() {
        for format in ["sagemaker_data_capture", "dynamo_trace"] {
            for target in [None, Some(2)] {
                let mut value = fixed_schedule_value();
                value["datasets"] = json!([{
                    "type": "file", "format": format, "path": "/trace.jsonl",
                    "sampling": "sequential", "options": {}
                }]);
                value["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
                if let Some(target) = target {
                    value["phases"][0]["prefill_concurrency"] = json!(target);
                }
                let error =
                    validate(&cfg(value)).expect_err("fixed timing refuses the ramp itself");
                let expected = if format == "dynamo_trace" {
                    "graph phase 0 fixed_schedule phases own their arrival timing and do not accept ramps"
                } else {
                    "Phase 'profiling': fixed_schedule phases do not accept prefill_ramp; remove prefill_ramp"
                };
                assert_eq!(error.to_string(), expected);
            }
        }
    }

    /// `timing_mode` is not a scheduling selector: execution projects the phase
    /// into `PhaseSpec` with an exhaustive typed conversion that has no
    /// timing-mode field (`aiperf_workloads::input::execution_input`), so an
    /// `agentic_replay`-stamped phase keeps its authored kind and the targeted
    /// prefill ramp reaches the same ramp path as any other phase.
    /// Validation must agree with that and refuse only the orphan ramp.
    #[test]
    fn agentic_replay_timing_keeps_the_orphan_prefill_ramp_rule() {
        let mut targeted = valid_value();
        targeted["phases"][0]["timing_mode"] = json!("agentic_replay");
        targeted["phases"][0]["prefill_concurrency"] = json!(1);
        targeted["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
        validate(&cfg(targeted)).expect("a targeted prefill ramp runs under replay timing");

        let mut orphan = valid_value();
        orphan["phases"][0]["timing_mode"] = json!("agentic_replay");
        orphan["phases"][0]["prefill_ramp"] = json!({"duration": 5.0, "strategy": "linear"});
        let error = validate(&cfg(orphan)).expect_err("the orphan ramp is still refused");
        assert_eq!(
            error.to_string(),
            "Phase 'profiling': prefill_ramp requires prefill_concurrency"
        );
    }

    #[test]
    fn rate_phase_prefill_ramp_with_a_target_is_accepted() {
        let mut value = valid_value();
        value["phases"] = json!([{
            "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "seamless": false,
            "type": "poisson", "rate": 5.0, "concurrency": 8, "requests": 100,
            "prefill_concurrency": 4,
            "prefill_ramp": {"duration": 5.0, "strategy": "linear"}
        }]);
        validate(&cfg(value)).expect("a targeted prefill ramp is valid");
    }

    /// Accepted at validation; the per-turn enforcement lives in the
    /// user-centric workload (canonical oracle citation: the scheduling spec's
    /// user-centric section).
    #[test]
    fn user_centric_prefill_accepted_at_validation() {
        let mut v = valid_value();
        v["endpoint"]["streaming"] = json!(true);
        v["phases"] = json!([user_centric_phase(
            json!({"requests": 8, "prefill_concurrency": 2})
        )]);
        assert!(validate(&cfg(v)).is_ok());
    }

    /// The prefill-within-concurrency bound runs ahead of the phase-kind rules
    /// in `validate` and holds for user-centric phases exactly as for
    /// request-rate phases.
    #[test]
    fn user_centric_prefill_cannot_exceed_concurrency() {
        let err = user_centric_error(json!({
            "requests": 8,
            "concurrency": 2,
            "prefill_concurrency": 3
        }));
        assert!(
            err.contains("prefill_concurrency (3) cannot exceed concurrency (2)"),
            "{err}"
        );
    }

    // ---- cache-bust structural validation ----------------------------------

    /// A synthetic dataset carrying a cache-bust target.
    fn synthetic_with_cache_bust(target: &str) -> serde_json::Value {
        json!([{
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm",
                "batch_size": 1,
                "isl": {"mean": 128.0},
                "cache_bust": {"target": target}
            },
            "sampling": "sequential",
            "turn_delay_ratio": 1.0
        }])
    }

    #[test]
    fn cache_bust_acceptance_does_not_depend_on_endpoint_id() {
        for endpoint_type in ["chat", "completions", "vendor/custom-endpoint"] {
            let mut v = valid_value();
            v["endpoint"]["type"] = json!(endpoint_type);
            v["datasets"] = synthetic_with_cache_bust("system_prefix");
            assert!(validate(&cfg(v)).is_ok(), "{endpoint_type}");
        }
    }

    #[test]
    fn cache_bust_none_target_ok() {
        let mut v = valid_value();
        v["endpoint"]["type"] = json!("completions");
        v["datasets"] = synthetic_with_cache_bust("none");
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn cache_bust_media_uuids_requires_a_rid_target() {
        for target in [
            "none",
            "warmup_isolation_system",
            "warmup_isolation_first_turn",
        ] {
            let mut v = valid_value();
            v["datasets"] = synthetic_with_cache_bust(target);
            v["datasets"][0]["prompts"]["cache_bust"]["media_uuids"] = json!(true);
            let err = validate(&cfg(v)).unwrap_err().to_string();
            assert!(
                err.contains(
                    "--cache-bust-media-uuids requires a RID --cache-bust target \
                     (system_prefix, system_suffix, first_turn_prefix, first_turn_suffix)"
                ),
                "{target}: {err}"
            );
        }
    }

    #[test]
    fn cache_bust_media_uuids_validates_every_dataset_block() {
        let mut v = valid_value();
        let first = synthetic_with_cache_bust("first_turn_prefix");
        let mut later = synthetic_with_cache_bust("none");
        later[0]["prompts"]["cache_bust"]["media_uuids"] = json!(true);
        v["datasets"] = json!([first[0].clone(), later[0].clone()]);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(
            err.contains("requires a RID --cache-bust target") && err.ends_with("got none"),
            "{err}"
        );
    }

    #[test]
    fn cache_bust_media_uuids_requires_chat() {
        let mut v = valid_value();
        v["endpoint"]["type"] = json!("completions");
        v["datasets"] = synthetic_with_cache_bust("first_turn_prefix");
        v["datasets"][0]["prompts"]["cache_bust"]["media_uuids"] = json!(true);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert_eq!(
            err,
            "--cache-bust-media-uuids requires endpoint type 'chat', got 'completions'"
        );
    }

    #[test]
    fn cache_bust_media_uuids_chat_requirement_uses_the_selected_dataset() {
        let mut v = valid_value();
        v["endpoint"]["type"] = json!("completions");
        let selected = synthetic_with_cache_bust("none");
        let mut later = synthetic_with_cache_bust("first_turn_prefix");
        later[0]["prompts"]["cache_bust"]["media_uuids"] = json!(true);
        v["datasets"] = json!([selected[0].clone(), later[0].clone()]);
        validate(&cfg(v)).expect(
            "a later dataset's media policy must not reject the selected completions dataset",
        );
    }

    #[test]
    fn cache_bust_media_uuids_accepts_rid_chat_and_defaults_off() {
        let mut enabled = valid_value();
        enabled["datasets"] = synthetic_with_cache_bust("system_suffix");
        enabled["datasets"][0]["prompts"]["cache_bust"]["media_uuids"] = json!(true);
        validate(&cfg(enabled)).expect("RID chat enables media UUID suffixing");

        let mut disabled = valid_value();
        disabled["endpoint"]["type"] = json!("completions");
        disabled["datasets"] = synthetic_with_cache_bust("system_suffix");
        disabled["datasets"][0]["prompts"]["cache_bust"]["media_uuids"] = json!(false);
        validate(&cfg(disabled)).expect("an explicit false keeps the prior endpoint contract");
    }

    #[test]
    fn cache_bust_media_uuids_uses_the_effective_synthesis_target() {
        let mut disabled = valid_value();
        disabled["datasets"] = json!([{
            "sampling": "sequential", "options": {}, "type": "file",
            "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "cache_bust": {"target": "system_suffix", "media_uuids": true},
            "synthesis": {"cache_bust_target": "none"},
        }]);
        let err = validate(&cfg(disabled)).unwrap_err().to_string();
        assert!(
            err.contains("requires a RID --cache-bust target") && err.ends_with("got none"),
            "{err}"
        );

        let mut enabled = valid_value();
        enabled["datasets"] = json!([{
            "sampling": "sequential", "options": {}, "type": "file",
            "path": "/tmp/trace.jsonl", "format": "mooncake_trace",
            "cache_bust": {"target": "none", "media_uuids": true},
            "synthesis": {"cache_bust_target": "first_turn_prefix"},
        }]);
        validate(&cfg(enabled)).expect("a RID synthesis target enables media UUID suffixing");
    }

    // ---- validate_agentic_cache_warmup -------------------------------------

    #[test]
    fn agentic_warmup_without_weka_rejected() {
        let mut v = valid_value();
        v["phases"][0]["agentic_cache_warmup_duration"] = json!(30.0);
        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("requires a weka reconstruction run"), "{err}");
    }

    /// Both weka arms consume the substage, so either spelling accepts.
    #[test]
    fn agentic_warmup_accepted_under_any_replay_engine() {
        for mode in ["trajectory", "graph"] {
            let mut v = valid_value();
            v["replay_engine"] = json!(mode);
            v["phases"][0]["agentic_cache_warmup_duration"] = json!(30.0);
            assert!(validate(&cfg(v)).is_ok(), "rejected under {mode}");
        }
    }

    #[test]
    fn agentic_warmup_with_agentic_timing_mode_ok() {
        let mut v = valid_value();
        v["phases"][0]["agentic_cache_warmup_duration"] = json!(30.0);
        v["phases"][0]["timing_mode"] = json!("agentic_replay");
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn agentic_warmup_deferred_when_scenario_set() {
        // Scenario-locked timing_mode is resolved at runtime; defer (do not raise).
        let mut v = valid_value();
        v["scenario"] = json!("inferencex-agentx-mvp");
        v["phases"][0]["agentic_cache_warmup_duration"] = json!(30.0);
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn agentic_warmup_limits_are_mutually_exclusive_across_phases() {
        let mut v = valid_value();
        v["replay_engine"] = json!("graph");
        v["phases"][0]["agentic_cache_warmup_duration"] = json!(30.0);
        let mut warmup = v["phases"][0].clone();
        warmup["name"] = json!("warmup");
        // Keep the clone oracle-legal: a reserved name requires the matching
        // kind, and a warmup phase must be excluded from results
        // — otherwise those rules fire ahead of the one under test.
        warmup["kind"] = json!("warmup");
        warmup["exclude_from_results"] = json!(true);
        warmup["warmup_requests_per_lane"] = json!(4);
        v["phases"].as_array_mut().unwrap().push(warmup);

        let err = validate(&cfg(v)).unwrap_err().to_string();
        assert!(err.contains("mutually exclusive"), "{err}");
    }

    // ---- validate_warmup_isolation_not_agentic_replay ----------------------------------

    #[test]
    fn warmup_isolation_rejected_with_agentic_replay() {
        let mut config = valid_value();
        config["datasets"] = synthetic_with_cache_bust("warmup_isolation_system");
        config["datasets"][0]["system_prompt"] = json!("exact prompt");
        config["phases"][0]["timing_mode"] = json!("agentic_replay");
        let err = validate(&cfg(config))
            .expect_err("warmup-isolation with agentic_replay must be rejected");
        assert!(
            err.to_string().contains("agentic_replay"),
            "error should mention agentic_replay: {err}"
        );
    }

    #[test]
    fn warmup_isolation_accepted_without_agentic_replay() {
        let mut config = valid_value();
        config["datasets"] = synthetic_with_cache_bust("warmup_isolation_system");
        config["datasets"][0]["system_prompt"] = json!("exact prompt");
        validate(&cfg(config)).expect("warmup-isolation without agentic_replay should be accepted");
    }

    fn recorded_agent_dataset(
        graph: serde_json::Value,
        options: serde_json::Value,
    ) -> serde_json::Value {
        let mut graph = graph;
        // The wire requires the materialized graph members; the probe under
        // test overrides its one field.
        let defaults = serde_json::to_value(RecordedAgentGraphConfig::default())
            .expect("default graph serializes");
        let object = graph.as_object_mut().expect("graph is an object");
        for (key, value) in defaults.as_object().expect("defaults object") {
            object.entry(key.clone()).or_insert_with(|| value.clone());
        }
        json!([{
            "type": "file",
            "format": "agent_recording",
            "sampling": "sequential",
            "options": options,
            "path": "/tmp/recording.json",
            "graph": graph
        }])
    }

    #[test]
    fn recorded_agent_import_contract_defaults_to_auto_without_authored_subagent_control() {
        let graph: RecordedAgentGraphConfig = serde_json::from_value(
            serde_json::to_value(RecordedAgentGraphConfig::default()).unwrap(),
        )
        .unwrap();
        assert_eq!(graph.source_format, RecordedAgentSourceFormat::Auto);
        assert_eq!(graph.include_subagents, None);
        assert_eq!(
            serde_json::to_value(&graph).unwrap()["source_format"],
            "auto"
        );
    }

    #[test]
    fn eval_run_binding_only_admits_the_eval_run_format_with_its_own_cache_policy() {
        let binding = json!({
            "schema": "aiperf.eval.replay-binding/1",
            "plan_digest": "1".repeat(64),
            "plan_sha256": "2".repeat(64),
            "hardware": "test",
            "cache_isolation": "fresh",
            "trials": [],
        });
        let mut wrong_format = valid_value();
        wrong_format["datasets"] = recorded_agent_dataset(
            json!({"source_format": "aiperf_trajectory", "eval_run": binding}),
            json!({}),
        );
        let error = validate(&cfg(wrong_format)).unwrap_err().to_string();
        assert!(
            error.contains("eval_run requires source_format=eval_run"),
            "unexpected error: {error}"
        );

        let mut conflicting_policy = valid_value();
        conflicting_policy["datasets"] = recorded_agent_dataset(
            json!({"source_format": "eval_run", "eval_run": binding, "cache_isolation": "fresh"}),
            json!({}),
        );
        let error = validate(&cfg(conflicting_policy)).unwrap_err().to_string();
        assert!(
            error.contains("its own cache-isolation policy"),
            "unexpected error: {error}"
        );
    }

    /// Hermès/EXO request-only recordings replay with the one fixed-history
    /// policy; no authored request-replay policy block exists, so the strict
    /// graph config refuses one rather than silently ignoring it.
    #[test]
    fn request_only_sources_accept_no_authored_request_replay_policy() {
        let mut valid = valid_value();
        valid["datasets"] = recorded_agent_dataset(json!({"source_format": "hermes"}), json!({}));
        validate(&cfg(valid)).expect("a plain request-only source is accepted");

        for source in ["hermes", "exo_hermes_sanity_checks", "codex"] {
            assert!(
                serde_json::from_value::<RecordedAgentGraphConfig>(json!({
                    "source_format": source,
                    "request_replay": {"mode": "fixed_history"}
                }))
                .is_err(),
                "{source} must refuse an authored request_replay block"
            );
        }
    }

    #[test]
    fn recorded_agent_import_contract_rejects_tools_and_sampling_for_session_sources() {
        // Whole-system replay admits execute_tools for the closed shell
        // registry's families (trajectory/ATIF); Codex and Claude sessions
        // carry tools outside that registry and keep the blanket rejection.
        for source in ["codex", "claude_code"] {
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(
                json!({"source_format": source, "execute_tools": true}),
                json!({}),
            );
            assert!(
                validate(&cfg(value))
                    .unwrap_err()
                    .to_string()
                    .contains("execute_tools")
            );
        }
        for source in ["harbor_atif", "aiperf_trajectory"] {
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(
                json!({"source_format": source, "execute_tools": true}),
                json!({}),
            );
            validate(&cfg(value)).unwrap_or_else(|error| {
                panic!("shell-registry families admit execute_tools ({source}): {error}")
            });
        }
    }

    #[test]
    fn recorded_agent_import_contract_rejects_session_tool_settings_and_scenario() {
        for source in ["codex", "claude_code"] {
            for (field, graph) in [
                (
                    "tool_image",
                    json!({"source_format": source, "tool_image": "tools:latest"}),
                ),
                (
                    "pinch_image",
                    json!({"source_format": source, "pinch_image": "pinch:latest"}),
                ),
            ] {
                let mut value = valid_value();
                value["datasets"] = recorded_agent_dataset(graph, json!({}));
                let error = validate(&cfg(value)).unwrap_err().to_string();
                assert!(error.contains(field), "{source}: {error}");
            }
        }
        // Shell families record no task environment of their own; the
        // operator-supplied image is their only Docker environment.
        for source in ["harbor_atif", "aiperf_trajectory"] {
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(
                json!({"source_format": source, "execute_tools": true, "tool_image": "tools:latest"}),
                json!({}),
            );
            validate(&cfg(value)).unwrap_or_else(|error| {
                panic!("shell-registry families admit an operator tool image ({source}): {error}")
            });
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(
                json!({"source_format": source, "pinch_image": "pinch:latest"}),
                json!({}),
            );
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(error.contains("pinch_image"), "{source}: {error}");
        }
        for source in ["codex", "claude_code", "harbor_atif", "aiperf_trajectory"] {
            let mut value = valid_value();
            value["scenario"] = json!("recorded-agent-default");
            value["datasets"] = recorded_agent_dataset(json!({"source_format": source}), json!({}));
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(
                error.contains("recorded-agent-default"),
                "{source}: {error}"
            );
        }
    }

    #[test]
    fn recorded_agent_import_contract_limits_subagents_to_explicit_claude_sources() {
        for source in [
            "codex",
            "mini_swe_agent",
            "harbor_atif",
            "aiperf_trajectory",
        ] {
            for include_subagents in [true, false] {
                let mut value = valid_value();
                value["datasets"] = recorded_agent_dataset(
                    json!({"source_format": source, "include_subagents": include_subagents}),
                    json!({}),
                );
                let error = validate(&cfg(value)).unwrap_err().to_string();
                assert!(error.contains("include_subagents"), "{source}: {error}");
            }
        }

        for include_subagents in [None, Some(true), Some(false)] {
            let mut value = valid_value();
            let mut graph = json!({"source_format": "claude_code"});
            if let Some(include_subagents) = include_subagents {
                graph["include_subagents"] = json!(include_subagents);
            }
            value["endpoint"]["type"] = json!("messages");
            value["datasets"] = recorded_agent_dataset(graph, json!({}));
            assert!(validate(&cfg(value)).is_ok());
        }
    }

    #[test]
    fn recorded_agent_import_contract_requires_messages_for_explicit_claude() {
        let mut value = valid_value();
        value["datasets"] =
            recorded_agent_dataset(json!({"source_format": "claude_code"}), json!({}));
        let error = validate(&cfg(value)).unwrap_err().to_string();
        assert!(error.contains("messages"), "{error}");

        let mut auto = valid_value();
        auto["datasets"] = recorded_agent_dataset(json!({"source_format": "auto"}), json!({}));
        assert!(validate(&cfg(auto)).is_ok());
    }

    #[test]
    fn recorded_agent_public_schema_and_endpoint_dialect_match_native_config() {
        let schema_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/config/v2/aiperf-config.schema.json");
        let schema: serde_json::Value =
            serde_json::from_slice(&std::fs::read(schema_path).expect("external schema"))
                .expect("valid external schema");
        // Both sources record OpenAI chat-dialect wires: each is in the
        // public enum, validates under the default chat endpoint, and refuses
        // every non-chat endpoint at plan time.
        for source in ["harbor_atif", "aiperf_trajectory"] {
            assert!(
                schema["$defs"]["RecordedAgentGraphConfig"]["properties"]["sourceFormat"]["enum"]
                    .as_array()
                    .expect("source enum")
                    .contains(&json!(source)),
                "{source} is in the public sourceFormat enum"
            );

            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(json!({"source_format": source}), json!({}));
            assert!(validate(&cfg(value.clone())).is_ok(), "{source}");
            for endpoint in ["messages", "responses"] {
                value["endpoint"]["type"] = json!(endpoint);
                let error = validate(&cfg(value.clone())).unwrap_err().to_string();
                assert!(
                    error.contains("endpoint type chat"),
                    "{source} {endpoint}: {error}"
                );
            }
        }
    }

    #[test]
    fn atif_aggregated_steps_reconstruct_is_harbor_atif_only() {
        for source in [
            "auto",
            "mini_swe_agent",
            "codex",
            "claude_code",
            "hermes",
            "exo_hermes_sanity_checks",
        ] {
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(
                json!({"source_format": source, "atif_aggregated_steps": "reconstruct"}),
                json!({}),
            );
            let error = validate(&cfg(value)).unwrap_err().to_string();
            assert!(error.contains("atif_aggregated_steps"), "{source}: {error}");
        }

        for policy in ["refuse", "reconstruct"] {
            let mut value = valid_value();
            value["datasets"] = recorded_agent_dataset(
                json!({"source_format": "harbor_atif", "atif_aggregated_steps": policy}),
                json!({}),
            );
            assert!(
                validate(&cfg(value)).is_ok(),
                "harbor_atif with atif_aggregated_steps={policy} must validate"
            );
        }

        let mut default_policy = valid_value();
        default_policy["datasets"] =
            recorded_agent_dataset(json!({"source_format": "harbor_atif"}), json!({}));
        assert!(
            validate(&cfg(default_policy)).is_ok(),
            "harbor_atif with the default refuse policy must validate"
        );
    }

    #[test]
    fn recorded_agent_import_contract_preserves_strict_graph_format_and_fields() {
        let mut invalid_format = valid_value();
        invalid_format["datasets"] = json!([{
            "type": "file",
            "format": "single_turn",
            "sampling": "sequential",
            "options": {},
            "path": "/tmp/recording.json",
            "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "codex"}
        }]);
        let error = validate(&cfg(invalid_format)).unwrap_err().to_string();
        assert!(error.contains("agent_recording"), "{error}");

        let error = serde_json::from_value::<RecordedAgentGraphConfig>(json!({
            "source_format": "codex",
            "unsupported": true
        }))
        .unwrap_err()
        .to_string();
        assert!(error.contains("unsupported"), "{error}");
    }

    #[test]
    fn recorded_agent_import_contract_parses_config_and_cli_source_spellings() {
        for (input, expected) in [
            ("auto", RecordedAgentSourceFormat::Auto),
            ("mini_swe_agent", RecordedAgentSourceFormat::MiniSweAgent),
            ("mini-swe-agent", RecordedAgentSourceFormat::MiniSweAgent),
            ("codex", RecordedAgentSourceFormat::Codex),
            ("claude_code", RecordedAgentSourceFormat::ClaudeCode),
            ("claude-code", RecordedAgentSourceFormat::ClaudeCode),
            ("harbor_atif", RecordedAgentSourceFormat::HarborAtif),
            ("hermes", RecordedAgentSourceFormat::Hermes),
            (
                "exo_hermes_sanity_checks",
                RecordedAgentSourceFormat::ExoHermesSanityChecks,
            ),
            (
                "aiperf_trajectory",
                RecordedAgentSourceFormat::AiperfTrajectory,
            ),
            (
                "aiperf-trajectory",
                RecordedAgentSourceFormat::AiperfTrajectory,
            ),
        ] {
            assert_eq!(
                input.parse::<RecordedAgentSourceFormat>().unwrap(),
                expected
            );
            // The wire DTO is single-spelling: only the canonical snake_case
            // decodes through serde; the kebab aliases are authoring-surface
            // spellings owned by the FromStr parser.
            let mut wire = serde_json::to_value(RecordedAgentGraphConfig::default())
                .expect("default graph serializes");
            wire["source_format"] = json!(expected.to_string());
            assert_eq!(
                serde_json::from_value::<RecordedAgentGraphConfig>(wire)
                    .unwrap()
                    .source_format,
                expected
            );
        }
        let error = "unsupported"
            .parse::<RecordedAgentSourceFormat>()
            .unwrap_err()
            .to_string();
        assert!(error.contains("mini_swe_agent"), "{error}");
        assert!(!error.contains("unsupported"), "{error}");
    }

    #[test]
    fn recorded_agent_tool_execution_rejects_dry_run() {
        let mut v = valid_value();
        v["transport"] = json!({"type": "dry_run"});
        v["datasets"] = recorded_agent_dataset(json!({"execute_tools": true}), json!({}));
        let err = validate(&cfg(v)).expect_err("dry-run transport must be rejected");
        assert!(err.to_string().contains("dry_run"), "{err}");
    }

    #[test]
    fn recorded_agent_tool_config_rejects_images_without_tools_and_open_loop() {
        let mut image_without_tools = valid_value();
        image_without_tools["datasets"] =
            recorded_agent_dataset(json!({"pinch_image": "pinch:latest"}), json!({}));
        let err = validate(&cfg(image_without_tools))
            .expect_err("tool images require tool execution")
            .to_string();
        assert!(
            err.contains("pinch_image") && err.contains("execute_tools"),
            "{err}"
        );

        let mut open_loop = valid_value();
        open_loop["datasets"] = recorded_agent_dataset(
            json!({"execute_tools": true}),
            json!({"open_loop_replay": true}),
        );
        let err = validate(&cfg(open_loop))
            .expect_err("open-loop replay cannot retain trace-local tool ordering")
            .to_string();
        assert!(err.contains("open_loop_replay"), "{err}");
    }

    // ---- validate_conversation_id_previous_response_id -----------------------

    /// A valid config with endpoint type `responses` — the WebSocket Responses
    /// dialect merges `endpoint.extra` into every `response.create` body.
    fn valid_responses_config() -> serde_json::Value {
        let mut v = valid_value();
        v["endpoint"]["type"] = json!("responses");
        v
    }

    #[test]
    fn extra_with_both_conversation_id_and_previous_response_id_rejected() {
        let mut v = valid_responses_config();
        v["endpoint"]["extra"] = json!({
            "conversation_id": "conv-1",
            "previous_response_id": "resp-1"
        });
        let err = validate(&cfg(v))
            .expect_err("both fields together must be rejected")
            .to_string();
        assert!(err.contains("conversation_id"), "{err}");
        assert!(err.contains("previous_response_id"), "{err}");
    }

    #[test]
    fn extra_with_only_conversation_id_accepted() {
        let mut v = valid_responses_config();
        v["endpoint"]["extra"] = json!({"conversation_id": "conv-1"});
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn extra_with_only_previous_response_id_accepted() {
        let mut v = valid_responses_config();
        v["endpoint"]["extra"] = json!({"previous_response_id": "resp-1"});
        assert!(validate(&cfg(v)).is_ok());
    }

    #[test]
    fn extra_without_either_field_accepted() {
        let mut v = valid_responses_config();
        v["endpoint"]["extra"] = json!({"max_output_tokens": 100});
        assert!(validate(&cfg(v)).is_ok());
    }

    // ---- validate_fixed_schedule_timing_data --------------------

    /// A config whose single phase is a `fixed_schedule` replay.
    fn fixed_schedule_value() -> serde_json::Value {
        let mut value = valid_value();
        value["phases"][0] = json!({"auto_offset": true,
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "seamless": false,
            "type": "fixed_schedule"
        });
        value
    }

    /// Oracle `TimingResolver._validate_fixed_schedule_timing` raises
    /// `"Phase '{p}' uses fixed_schedule, but could not verify timing data for
    /// dataset '{d}'"` when no dataset produced a timing entry at config
    /// resolution; a synthetic-only run has none (oracle `DatasetResolver`
    /// records timing entries only for file and public datasets). The native
    /// wire is the canonical single-dataset list and drops plan-layer dataset
    /// names at lowering, so the label is the oracle's default instance name
    /// `'default'`.
    #[test]
    fn fixed_schedule_synthetic_dataset_fails_timing_verification() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"value": 8.0}, "osl": {"value": 8.0}}
        }]);
        let error = validate(&cfg(value))
            .expect_err("fixed_schedule over a synthetic dataset must fail at resolution");
        assert!(
            format!("{error:#}").contains(
                "Phase 'profiling' uses fixed_schedule, but could not verify timing data \
                 for dataset 'default'"
            ),
            "unexpected error: {error:#}"
        );
    }

    /// Oracle raises
    /// `"Phase '{p}' uses fixed_schedule which requires timestamp or delay
    /// fields in the dataset, but dataset '{d}' has no timing data in its
    /// first record"` when the resolved timing entry is not `True`. Public
    /// datasets resolve the entry from loader metadata
    /// (`PublicDatasetLoaderMetadata.has_timing_data` defaults to `False`),
    /// and `sharegpt` declares none
    /// (`plugin/plugins.yaml` public_dataset_loader section).
    #[test]
    fn fixed_schedule_public_dataset_without_timing_metadata_fails() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "sharegpt", "format": "single_turn",
            "source": {"type": "hugging_face", "dataset": "sharegpt"}
        }]);
        let error = validate(&cfg(value))
            .expect_err("fixed_schedule over a timing-less public dataset must fail");
        assert!(
            format!("{error:#}").contains(
                "Phase 'profiling' uses fixed_schedule which requires timestamp or delay \
                 fields in the dataset, but dataset 'default' has no timing data in its \
                 first record"
            ),
            "unexpected error: {error:#}"
        );
    }

    /// The oracle's `exgentic` and `exgentic_v2` public loaders declare
    /// `has_timing_data: true` (`plugin/plugins.yaml:1757,1772`) — one of the
    /// catalog's timing-enabled entries, alongside the `weka_trace` corpora —
    /// so fixed_schedule over them resolves.
    #[test]
    fn fixed_schedule_public_dataset_with_timing_metadata_passes() {
        for name in ["exgentic", "exgentic_v2"] {
            let mut value = fixed_schedule_value();
            value["datasets"] = json!([{"sampling": "sequential", "options": {},
                "type": "public", "name": name, "format": "exgentic",
                "source": {"type": "hugging_face", "dataset": "Exgentic/agent-llm-traces"}
            }]);
            validate(&cfg(value)).unwrap_or_else(|error| {
                panic!("fixed_schedule over public dataset {name} must pass: {error:#}")
            });
        }
    }

    /// Inline records resolve timing from the first record's
    /// `timestamp`/`delay` fields; a dict-shaped `records` pools map probes
    /// the first pool's first record.
    #[test]
    fn fixed_schedule_inline_records_require_timing_fields() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "records": [{"text": "hello"}]}]);
        let error =
            validate(&cfg(value)).expect_err("inline records without timestamp/delay must fail");
        assert!(
            format!("{error:#}").contains(
                "Phase 'profiling' uses fixed_schedule which requires timestamp or delay \
                 fields in the dataset, but dataset 'default' has no timing data in its \
                 first record"
            ),
            "unexpected error: {error:#}"
        );

        for records in [
            json!([{"timestamp": 12.5, "text": "hello"}]),
            json!([{"delay": 0.25, "text": "hello"}]),
        ] {
            let mut value = fixed_schedule_value();
            value["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "records": records}]);
            validate(&cfg(value))
                .unwrap_or_else(|error| panic!("records with timing fields must pass: {error:#}"));
        }

        // A pools map is only a legal `records` shape for `random_pool`
        // (`_validate_source_xor`), whose rows are flat — the first-pool
        // probe reads root-level timing there.
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "format": "random_pool", "records": {"pool_a": [{"timestamp": 3.0}], "pool_b": [{}]}}]);
        validate(&cfg(value)).expect("pool records with timing fields must pass");

        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {}, "type": "file", "format": "random_pool", "records": {"pool_a": [{"text": "hello"}]}}]);
        let error =
            validate(&cfg(value)).expect_err("pool records without timestamp/delay must fail");
        assert!(
            format!("{error:#}").contains("has no timing data in its first record"),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn fixed_schedule_multiturn_records_probe_first_nested_turn() {
        for format in [None, Some("multi_turn")] {
            for records in [
                json!([{"turns": [{"text": "root", "timestamp": 0}]}]),
                json!([{"turns": [{"text": "root", "delay": 1}]}]),
            ] {
                let mut value = fixed_schedule_value();
                value["datasets"] = json!([{"type": "file", "format": format, "sampling": "sequential", "options": {}, "records": records}]);
                validate(&cfg(value)).expect("first nested turn supplies timing");
            }
            for records in [
                json!([{"turns": []}]),
                json!([{"turns": {"timestamp": 0}}]),
                json!([{"turns": [{"timestamp": null, "delay": null}]}]),
                json!([{"turns": [{"text": "root"}, {"timestamp": 1}]}]),
                json!([{"turns": [{}]}, {"turns": [{"timestamp": 1}]}]),
                json!([{"metadata": {"timestamp": 0}, "turns": [{}]}]),
            ] {
                let mut value = fixed_schedule_value();
                value["datasets"] = json!([{"type": "file", "format": format, "sampling": "sequential", "options": {}, "records": records}]);
                let error = validate(&cfg(value)).expect_err("first turn has no timing");
                assert!(format!("{error:#}").contains("has no timing data in its first record"));
            }
        }
        // A pools map is only a legal `records` shape for `random_pool`
        // (`_validate_source_xor`), whose rows are flat — the first-pool
        // probe reads root-level timing there.
        for (records, expect_pass) in [
            (json!({"first": [{"timestamp": 3.0}], "second": [{}]}), true),
            (
                json!({"first": [{"text": "hello"}], "second": [{"timestamp": 1}]}),
                false,
            ),
        ] {
            let mut value = fixed_schedule_value();
            value["datasets"] = json!([{"type": "file", "format": "random_pool", "sampling": "sequential", "options": {}, "records": records}]);
            let result = validate(&cfg(value));
            if expect_pass {
                result.expect("first pool's first row supplies timing");
            } else {
                let error = result.expect_err("first pool's first row has no timing");
                assert!(
                    format!("{error:#}").contains("has no timing data in its first record"),
                    "unexpected error: {error:#}"
                );
            }
        }
        let nested = json!({"turns": [{"timestamp": 0}]});
        assert!(!record_has_timing(&nested, Some("single_turn")));
        assert!(record_has_timing(
            &json!({"timestamp": "loader-validates-type"}),
            Some("single_turn")
        ));
    }

    /// Formats whose loader always produces timing the generic first-record
    /// probe cannot see are accepted by type (oracle `_implicit_timing_types`);
    /// the native port carries the
    /// oracle's full five-format set, including Parquet `baseten_trace`
    /// (scheduled path, `aiperf_workloads::dataset::baseten`),
    /// graph-routed `tracelab`, and `weka_trace` (timing under `requests[].t`,
    /// usually a directory).
    #[test]
    fn fixed_schedule_implicit_timing_file_format_passes() {
        for format in IMPLICIT_TIMING_FORMATS {
            let mut value = fixed_schedule_value();
            value["datasets"] = json!([{"sampling": "sequential", "options": {},
                "type": "file", "path": "/tmp/trace.dat", "format": format
            }]);
            validate(&cfg(value)).unwrap_or_else(|error| {
                panic!("implicit-timing format {format} must pass: {error:#}")
            });
        }
    }

    /// A path-backed file in a probe-able format cannot be decided by static
    /// validation (the config layer performs no I/O); the CLI plan-time
    /// resolution probe owns that case and the engine keeps its post-load
    /// rejection as defense in depth.
    #[test]
    fn fixed_schedule_path_backed_file_defers_to_resolution_probe() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/tmp/trace.jsonl", "format": "mooncake_trace"
        }]);
        assert!(validate(&cfg(value)).is_ok());
    }

    /// A path-backed `dag_jsonl` source must reach the plan-time probe,
    /// which reads the first turn's timestamp. Static validation performs no
    /// I/O and must not refuse the conversation merely because its root has no
    /// timing fields. The nested probe also covers inline DAG records.
    #[test]
    fn fixed_schedule_dag_jsonl_uses_first_turn_timing() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "path": "/not-opened/dag.jsonl", "format": "dag_jsonl"
        }]);
        validate(&cfg(value)).expect("path-backed dag_jsonl defers its timing probe");

        let nested = json!({"turns": [{"timestamp": 0}]});
        assert!(record_has_timing(&nested, Some("dag_jsonl")));
        assert!(!record_has_timing(
            &json!({"turns": [{}]}),
            Some("dag_jsonl")
        ));
    }

    #[test]
    fn fixed_schedule_dag_jsonl_orchestrator_defers_to_child_timing() {
        assert!(record_has_timing(
            &json!({"orchestrator": true, "turns": []}),
            Some("dag_jsonl")
        ));
        assert!(
            !record_has_timing(&json!({"timestamp": 0, "turns": [{}]}), Some("dag_jsonl")),
            "the strict DAG conversation DTO forbids root-level timestamps"
        );

        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "format": "dag_jsonl", "records": [
                {"session_id": "root", "orchestrator": true, "rounds": 1,
                 "spawns": ["child"]},
                {"session_id": "child", "turns": [
                    {"messages": [{"role": "user", "content": "c0"}], "timestamp": 0}
                ]}
            ]
        }]);
        validate(&cfg(value)).expect("orchestrator timing is checked after lowering");
    }

    #[test]
    fn fixed_schedule_public_dag_jsonl_defers_to_lowered_graph_input() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "agentperf_v2", "format": "dag_jsonl",
            "source": {"type": "hugging_face_file",
                "dataset": "ArtificialAnalysis/agentperf-v2",
                "path_template": "{subset}.dag.jsonl"}
        }]);
        validate(&cfg(value)).expect("public DAG timing is checked after graph lowering");
    }

    /// A `dag_jsonl` fixed schedule replays recorded timestamps only, so a
    /// delay-only first turn (or root) is not timing data for it, while the
    /// multi-turn probe keeps the oracle's `timestamp`/`delay` contract. Inline
    /// DAG records reach static admission and are refused there.
    #[test]
    fn fixed_schedule_dag_jsonl_delay_is_not_timing() {
        for record in [
            json!({"turns": [{"delay": 500}]}),
            json!({"delay": 500, "turns": [{}]}),
        ] {
            assert!(!record_has_timing(&record, Some("dag_jsonl")), "{record}");
        }
        assert!(record_has_timing(
            &json!({"turns": [{"delay": 500}]}),
            Some("multi_turn")
        ));

        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "format": "dag_jsonl", "records": [
                {"session_id": "delayed", "turns": [
                    {"messages": [{"role": "user", "content": "d0"}], "delay": 500}
                ]}
            ]
        }]);
        let error = validate(&cfg(value.clone())).expect_err("delay-only DAG timing is refused");
        assert!(
            format!("{error:#}").contains(
                "add a `timestamp` to the first turn of every root conversation (a `delay` is not replayed)"
            ),
            "unexpected error: {error:#}"
        );
        value["datasets"][0]["records"][0]["turns"][0]["timestamp"] = json!(0);
        validate(&cfg(value)).expect("a timestamped first turn admits the DAG fixed schedule");
    }

    /// With neither a path nor records there is no first record to inspect, so
    /// the generic unverifiable-entry refusal still applies.
    #[test]
    fn fixed_schedule_dag_jsonl_without_a_source_stays_unverifiable() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "file", "format": "dag_jsonl"
        }]);
        let error = validate(&cfg(value)).expect_err("fixed_schedule must fail");
        assert!(
            format!("{error:#}").contains("could not verify timing data"),
            "unexpected error: {error:#}"
        );
    }

    /// A public dataset name missing from the catalog cannot be verified —
    /// the same "could not verify" failure the oracle raises when its resolved
    /// timing map has no entry for the phase's dataset.
    #[test]
    fn fixed_schedule_unknown_public_dataset_fails_timing_verification() {
        let mut value = fixed_schedule_value();
        value["datasets"] = json!([{"sampling": "sequential", "options": {},
            "type": "public", "name": "definitely_not_a_catalog_entry",
            "format": "single_turn",
            "source": {"type": "hugging_face", "dataset": "x/y"}
        }]);
        let error =
            validate(&cfg(value)).expect_err("an unknown public dataset cannot verify timing data");
        assert!(
            format!("{error:#}").contains("could not verify timing data"),
            "unexpected error: {error:#}"
        );
    }

    /// Non-fixed-schedule phases never consult dataset timing.
    #[test]
    fn non_fixed_schedule_phases_ignore_dataset_timing() {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "turn_delay_ratio": 1.0,
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"value": 8.0}, "osl": {"value": 8.0}}
        }]);
        assert!(validate(&cfg(value)).is_ok());
    }

    /// Every built-in graph replay format refuses an authored composition
    /// control on both the file and public spellings at authoring, naming the
    /// offending field.
    #[test]
    fn graph_replay_formats_reject_composition_controls() {
        let graph_file = |format: &str, extra: serde_json::Value| {
            let mut dataset = json!({"sampling": "sequential", "options": {},
                "type": "file", "format": format, "path": "/trace.jsonl"});
            dataset
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            dataset
        };
        let graph_public = |format: &str, extra: serde_json::Value| {
            let mut dataset = json!({"sampling": "sequential", "options": {},
                "type": "public", "name": "graph-public", "format": format,
                "source": {"type": "url", "url": "http://dry-run.invalid/trace.jsonl"}});
            dataset
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            dataset
        };
        let expect_refusal = |dataset: serde_json::Value, field: &str| {
            let mut value = valid_value();
            // `generated_agent` refuses every phase kind but `source_paced`
            // first, so give it one and reach the composition-control check.
            if dataset["format"] == "generated_agent" {
                let mut phase = source_paced_phase("profiling");
                phase["requests"] = json!(4);
                value["phases"] = json!([phase]);
            }
            value["datasets"] = json!([dataset]);
            let error = validate(&cfg(value)).expect_err("graph composition control");
            assert!(
                format!("{error:#}").contains(field),
                "refusal must name the control: {error:#}"
            );
        };
        // A verbatim system prompt is not a refused composition control: the
        // oracle injects it onto every conversation and the graph executor
        // carries it as the endpoint-level system message. Prove the refusal
        // is gone for every built-in format on both spellings.
        for format in crate::config::model::workload_kind::builtin_graph_formats() {
            for dataset in [
                graph_file(format, json!({"system_prompt": "host policy"})),
                graph_public(format, json!({"system_prompt": "host policy"})),
            ] {
                let mut value = valid_value();
                if dataset["format"] == "generated_agent" {
                    let mut phase = source_paced_phase("profiling");
                    phase["requests"] = json!(4);
                    value["phases"] = json!([phase]);
                }
                value["datasets"] = json!([dataset]);
                let outcome = validate(&cfg(value));
                assert!(
                    outcome.is_ok(),
                    "a graph system prompt must not be refused for format {format}: {outcome:?}"
                );
            }
        }
        // The other two controls refuse the same way, on one representative
        // file and one public graph dataset each.
        for (dataset, field) in [
            (
                graph_file(
                    "weka_trace",
                    json!({"context_mode": "deltas_with_responses"}),
                ),
                "context_mode",
            ),
            (
                graph_file("weka_trace", json!({"prefetch_media_urls": true})),
                "prefetch_media_urls",
            ),
            (
                graph_public(
                    "weka_trace",
                    json!({"context_mode": "deltas_with_responses"}),
                ),
                "context_mode",
            ),
            (
                graph_public("weka_trace", json!({"prefetch_media_urls": true})),
                "prefetch_media_urls",
            ),
        ] {
            expect_refusal(dataset, field);
        }
    }

    /// The refusal does not reach scheduled formats, auto-detect file formats,
    /// or an inactive (default-false) prefetch flag.
    #[test]
    fn graph_composition_control_refusal_scopes_to_graph_formats() {
        for dataset in [
            // A scheduled file format keeps the controls.
            json!({"sampling": "sequential", "options": {},
                "type": "file", "format": "single_turn", "path": "/trace.jsonl",
                "system_prompt": "host policy"}),
            // An omitted file format auto-detects at load; not refused here.
            json!({"sampling": "sequential", "options": {},
                "type": "file", "path": "/trace.jsonl", "system_prompt": "host policy"}),
            // Default-false prefetch is inactive and allowed on graph formats.
            json!({"sampling": "sequential", "options": {},
                "type": "file", "format": "weka_trace", "path": "/trace.jsonl",
                "prefetch_media_urls": false}),
        ] {
            let mut value = valid_value();
            value["datasets"] = json!([dataset]);
            validate(&cfg(value)).expect("in-scope configurations stay valid");
        }
    }

    fn generated_agent_value(phases: serde_json::Value) -> serde_json::Value {
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "type": "file",
            "path": "/tmp/profile.toml", "format": "generated_agent", "options": {}}]);
        value["phases"] = phases;
        value
    }

    /// Every generated_agent option key is refused on another format, on an
    /// unset format and on a public dataset, and accepted on generated_agent.
    #[test]
    fn generated_agent_option_keys_are_refused_on_other_formats() {
        for key in GENERATED_AGENT_OPTION_KEYS {
            for dataset in [
                json!({"sampling": "sequential", "type": "file", "format": "mooncake_trace",
                    "path": "/trace.jsonl", "options": {key: true}}),
                json!({"sampling": "sequential", "type": "file",
                    "path": "/trace.jsonl", "options": {key: true}}),
            ] {
                let mut value = valid_value();
                value["datasets"] = json!([dataset]);
                let error = validate_generated_agent_option_keys(&cfg(value))
                    .expect_err("a generated_agent key on another format is refused")
                    .to_string();
                assert!(
                    error.contains(&format!("dataset.options.{key}")),
                    "{key}: {error}"
                );
                assert!(error.contains("dataset[0]"), "{key}: {error}");
                let format = dataset["format"].as_str().unwrap_or("<unset>");
                assert!(error.contains(&format!("{format:?}")), "{key}: {error}");
            }
            let mut value = generated_agent_value(json!([source_paced_phase("profiling")]));
            value["datasets"][0]["options"] = json!({key: true});
            validate_generated_agent_option_keys(&cfg(value))
                .expect("generated_agent reads its own keys");
        }
        // Keys other formats own stay theirs.
        let mut value = valid_value();
        value["datasets"] = json!([{"sampling": "sequential", "type": "file",
            "format": "mooncake_trace", "path": "/trace.jsonl",
            "options": {"replay_speedup": 2.0}}]);
        validate_generated_agent_option_keys(&cfg(value)).expect("a mooncake key is accepted");
    }

    fn source_paced_phase(name: &str) -> serde_json::Value {
        json!({"name": name, "type": "source_paced", "exclude_from_results": false,
            "seamless": false})
    }

    #[test]
    fn generated_agent_accepts_one_source_paced_profiling_phase() {
        let value = generated_agent_value(json!([source_paced_phase("profiling")]));
        validate_generated_agent(&cfg(value)).expect("source_paced profiling phase");
    }

    #[test]
    fn generated_agent_refuses_other_phase_kinds() {
        for phase in [
            json!({"name": "profiling", "type": "concurrency", "concurrency": 8,
                "exclude_from_results": false, "seamless": false, "requests": 10}),
            json!({"name": "profiling", "type": "poisson", "rate": 5.0,
                "exclude_from_results": false, "seamless": false, "requests": 10}),
        ] {
            let error = validate_generated_agent(&cfg(generated_agent_value(json!([phase]))))
                .expect_err("non-source_paced phase is refused")
                .to_string();
            assert!(error.contains("must be source_paced"), "{error}");
        }
    }

    /// A `source_paced` warmup phase is accepted: the profile's
    /// load section sets the pace for the warmup tree set as well as the
    /// profiling one, so warmup is bounded by its own request, session or
    /// duration count instead of by a load flag.
    #[test]
    fn generated_agent_accepts_a_source_paced_warmup_phase() {
        for stop in [
            json!({"requests": 10}),
            json!({"sessions": 2}),
            json!({"duration": 30.0}),
        ] {
            let mut warmup = source_paced_phase("warmup");
            warmup["exclude_from_results"] = json!(true);
            for (key, value) in stop.as_object().unwrap() {
                warmup[key] = value.clone();
            }
            let value = generated_agent_value(json!([warmup, source_paced_phase("profiling"),]));
            validate_generated_agent(&cfg(value)).expect("source_paced warmup phase");
        }
    }

    /// A warmup phase with no stop of its own never ends, so the run never
    /// reaches profiling: the profile's stream duration never bounds a warmup
    /// tree, and the unbounded-warmup fallback needs a profiling duration this
    /// source does not author. Refuse it rather than run a warmup that hangs.
    #[test]
    fn generated_agent_refuses_an_unbounded_warmup_phase() {
        for mut warmup in [
            source_paced_phase("warmup"),
            // A custom-named phase with `exclude_from_results` executes as a
            // warmup, so it is held to the same rule.
            source_paced_phase("priming"),
        ] {
            warmup["exclude_from_results"] = json!(true);
            let error = validate_generated_agent(&cfg(generated_agent_value(json!([
                warmup,
                source_paced_phase("profiling"),
            ]))))
            .expect_err("an unbounded warmup phase is refused")
            .to_string();
            assert!(error.contains("must declare its own stop"), "{error}");
        }
    }

    /// `burst_phase_starts` would zero every planned tree's arrival offset, so
    /// an authored `true` is refused; an explicit `false` changes nothing and
    /// is accepted, and another format keeps the knob.
    #[test]
    fn generated_agent_refuses_burst_phase_starts() {
        let mut value = generated_agent_value(json!([source_paced_phase("profiling")]));
        value["burst_phase_starts"] = json!(true);
        let error = validate_generated_agent(&cfg(value.clone()))
            .expect_err("burst_phase_starts is refused")
            .to_string();
        assert!(error.contains("burst_phase_starts"), "{error}");
        assert!(error.contains("arrival schedule"), "{error}");

        value["burst_phase_starts"] = json!(false);
        validate_generated_agent(&cfg(value)).expect("an explicit false is inert");

        let mut other = valid_value();
        other["burst_phase_starts"] = json!(true);
        validate_generated_agent(&cfg(other)).expect("other formats keep the knob");
    }

    /// The warmup stop rule follows the phase's execution role, not its shape:
    /// a custom-named phase with no stop that is not excluded from results
    /// executes as profiling and is accepted, while the identical phase
    /// excluded from results executes as a warmup and is refused.
    #[test]
    fn generated_agent_accepts_an_unbounded_profiling_phase() {
        let phase = |exclude| {
            let mut phase = source_paced_phase("steady");
            phase["exclude_from_results"] = json!(exclude);
            phase
        };
        validate_generated_agent(&cfg(generated_agent_value(json!([phase(false)]))))
            .expect("an unbounded non-excluded custom phase is profiling");
        let error = validate_generated_agent(&cfg(generated_agent_value(json!([phase(true)]))))
            .expect_err("the same phase excluded from results is a warmup")
            .to_string();
        assert!(error.contains("must declare its own stop"), "{error}");
    }

    /// The `--warmup-*` load flags author a concurrency or rate kind on the
    /// warmup item, which stays refused. The refusal names
    /// the warmup flags, not the profiling ones.
    #[test]
    fn generated_agent_refuses_a_warmup_phase_that_is_not_source_paced() {
        for phase in [
            json!({"name": "warmup", "type": "concurrency", "concurrency": 2,
                "exclude_from_results": true, "seamless": false, "requests": 10}),
            json!({"name": "warmup", "type": "poisson", "rate": 5.0,
                "exclude_from_results": true, "seamless": false, "requests": 10}),
        ] {
            let error = validate_generated_agent(&cfg(generated_agent_value(json!([
                phase,
                source_paced_phase("profiling"),
            ]))))
            .expect_err("a non-source_paced warmup phase is refused")
            .to_string();
            assert!(error.contains("must be source_paced"), "{error}");
            assert!(error.contains("--warmup-concurrency"), "{error}");
            assert!(error.contains("--warmup-request-rate"), "{error}");
        }
    }

    /// A `source_paced` warmup phase may bound itself by requests, sessions or
    /// duration, but it may not author a `concurrency`: that field is the
    /// profiling phase's stream-count override and applies only to the
    /// profiling phase. A warmup tree keeps its profiling
    /// stream slot, so a warmup `concurrency` is `--warmup-concurrency` in
    /// config form — and because the plan's concurrency readers take the first
    /// override they find, accepting it would let a warmup phase change the
    /// profiling plan.
    #[test]
    fn generated_agent_refuses_a_concurrency_on_a_source_paced_warmup_phase() {
        let mut warmup = source_paced_phase("warmup");
        warmup["exclude_from_results"] = json!(true);
        warmup["requests"] = json!(10);
        warmup["concurrency"] = json!(4);
        let error = validate_generated_agent(&cfg(generated_agent_value(json!([
            warmup,
            source_paced_phase("profiling"),
        ]))))
        .expect_err("a concurrency on a source_paced warmup phase is refused")
        .to_string();
        assert!(error.contains("refuses a concurrency"), "{error}");
        assert!(error.contains("--warmup-concurrency"), "{error}");
    }

    /// The cache-pressure recycle would replay trees without stream or arrival
    /// pacing, so it is refused rather than silently degrading the pace.
    #[test]
    fn generated_agent_refuses_the_cache_pressure_warmup() {
        let mut warmup = source_paced_phase("warmup");
        warmup["exclude_from_results"] = json!(true);
        warmup["agentic_cache_warmup_duration"] = json!(30.0);
        let error = validate_generated_agent(&cfg(generated_agent_value(json!([
            warmup,
            source_paced_phase("profiling"),
        ]))))
        .expect_err("the cache-pressure warmup is refused for generated_agent")
        .to_string();
        assert!(error.contains("agentic_cache_warmup_duration"), "{error}");
        assert!(error.contains("stream or arrival pacing"), "{error}");
    }

    /// A phase request-cancellation policy would race the plan's own
    /// `abort_after_ms` on a planned-abort node, and the two settle a record
    /// identically, so the combination is refused rather than misattributed.
    /// The `agent:` block already refuses it for the same reason.
    #[test]
    fn generated_agent_refuses_a_request_cancellation_policy() {
        let mut phase = source_paced_phase("profiling");
        phase["cancellation"] = json!({"rate": 100.0, "delay": 0.0});
        let error = validate_generated_agent(&cfg(generated_agent_value(json!([phase]))))
            .expect_err("a request-cancellation policy is refused for generated_agent")
            .to_string();
        assert!(error.contains("refuses cancellation"), "{error}");
        assert!(error.contains("abort_after_ms"), "{error}");
    }

    #[test]
    fn generated_agent_accepts_multiple_worker_groups_with_unset_dispatch() {
        let mut value = generated_agent_value(json!([source_paced_phase("profiling")]));
        value["runtime"] =
            json!({"workers": null, "workers_min": null, "worker_groups": 2, "ui": "none"});
        let config = cfg(value);
        validate_generated_agent(&config).expect("worker groups are accepted");
        assert_eq!(
            crate::config::model::resolve_dispatch(&config),
            crate::config::model::DispatchMode::Independent
        );
    }

    #[test]
    fn generated_agent_refuses_centralized_dispatch_across_worker_groups() {
        let mut value = generated_agent_value(json!([source_paced_phase("profiling")]));
        value["runtime"] = json!({"workers": null, "workers_min": null, "worker_groups": 2,
            "dispatch": "centralized", "ui": "none"});
        let error = validate_generated_agent(&cfg(value))
            .expect_err("centralized is refused")
            .to_string();
        assert!(error.contains("dispatch: centralized"), "{error}");
        // One worker group has no controller lane, so the selector is inert.
        let mut value = generated_agent_value(json!([source_paced_phase("profiling")]));
        value["runtime"] = json!({"workers": null, "workers_min": null, "worker_groups": 1,
            "dispatch": "centralized", "ui": "none"});
        validate_generated_agent(&cfg(value)).expect("one group");
    }

    #[test]
    fn generated_agent_refuses_session_bounds_across_worker_groups() {
        let mut phase = source_paced_phase("profiling");
        phase["sessions"] = json!(4);
        let mut value = generated_agent_value(json!([phase]));
        value["runtime"] =
            json!({"workers": null, "workers_min": null, "worker_groups": 2, "ui": "none"});
        let error = validate_generated_agent(&cfg(value))
            .expect_err("sessions bound is refused")
            .to_string();
        assert!(error.contains("stream slot"), "{error}");
    }

    #[test]
    fn generated_agent_refusals_leave_other_datasets_alone() {
        let mut value = valid_value();
        value["runtime"] =
            json!({"workers": null, "workers_min": null, "worker_groups": 2, "ui": "none"});
        validate_generated_agent(&cfg(value)).expect("not a generated_agent run");
    }

    /// Config validation rejects an unrecognized `AIPERF_DATASET_HF_ROUTE`
    /// value instead of silently keeping the default route, and accepts every
    /// documented spelling (including unset).
    #[test]
    fn hf_route_validation_rejects_an_unknown_value_and_accepts_the_documented_ones() {
        for accepted in [
            None,
            Some("viewer"),
            Some("artifact"),
            Some("auto"),
            Some(" ARTIFACT "),
        ] {
            validate_hf_route_value(accepted)
                .unwrap_or_else(|error| panic!("{accepted:?} must validate: {error}"));
        }
        for rejected in ["", "artifactt", "viewer,artifact"] {
            let error = validate_hf_route_value(Some(rejected))
                .expect_err("an unrecognized spelling must fail validation")
                .to_string();
            assert!(
                error.contains("AIPERF_DATASET_HF_ROUTE"),
                "the error must name the variable: {error}"
            );
            assert!(
                error.contains("viewer, artifact, auto"),
                "the error must name the accepted spellings: {error}"
            );
        }
    }
}
