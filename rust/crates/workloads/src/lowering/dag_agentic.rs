// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `dag_jsonl` sources replayed by the native agentic replay engine.
//!
//! A graph workload whose `dag_jsonl` source runs under `timing_mode:
//! agentic_replay` (authored on a phase or locked by the run's scenario) is
//! never lowered as a graph: it compiles to prompt-program session trees
//! ([`crate::agentx::dag_replay`]) and binds to the same AgenticReplay phases
//! the WEKA and Mooncake agentic paths use. Combinations this route cannot
//! honor fail closed instead of silently replaying as a graph run.

use std::sync::Arc;

use crate::agentx::dag_replay::{DagReplayOptions, compile_dag_replay, select_dag_replay_lanes};
use crate::agentx::scenario::ScenarioSpec;
use crate::agentx::weka_dataset::TrajectoryLaneOptions;
use crate::graph::dag_source::load_dag_jsonl_program;
use crate::graph::input::dag_jsonl_delay_cap_ms;
use crate::input::dataset_input::validate_system_prompt_endpoint;
use crate::input::graph_input::{
    dag_jsonl_replay_system_prompt, graph_input_format, prepare_dag_jsonl_replay_input,
    validate_dag_jsonl_replay_input,
};
use crate::input::local_tokenizer::load_spec_tokenizer_unmeasured;
use crate::input::prepared_source::dataset_input_for_preparation;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::input::online_tokenizer::lower_workload_tokenizer;

use super::{
    CanonicalWorkloadPlan, DatasetLoadTimingPublisher, GraphWorkloadConfigV2, LoweringContext,
    OnlineTokenizerSourceResolver, PreparationDiagnostics, agentic_finite_replay_agreement,
    bind_agentic_replay_dataset, dispatch_for_run, materialized_trajectory_window,
    resolved_replay_engine,
};

const AGENTIC_REPLAY: &str = "agentic_replay";

/// Whether this graph workload takes the `dag_jsonl` agentic lowering: the
/// source is `dag_jsonl` and the run resolves to the trajectory replay engine
/// (`--replay-engine trajectory`, or unset under agentic timing — a phase
/// authors `agentic_replay` or the run's scenario locks it).
pub fn wants_dag_agentic(run: &BenchmarkRun, workload: &GraphWorkloadConfigV2) -> Result<bool> {
    if graph_input_format(&workload.dataset)? != "dag_jsonl" {
        return Ok(false);
    }
    Ok(resolved_replay_engine(run, workload)?.is_trajectory())
}

/// The run's registered scenario, resolved once per admission or lowering.
fn run_scenario(run: &BenchmarkRun) -> Option<ScenarioSpec> {
    run.cfg
        .scenario
        .as_deref()
        .and_then(crate::agentx::scenario::get_scenario)
}

/// Static admission shared by `config validate` and `profile`.
pub fn validate_dag_agentic_run(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
) -> Result<()> {
    validate_dag_agentic_run_with(run, workload, run_scenario(run).as_ref())
}

fn validate_dag_agentic_run_with(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
    scenario: Option<&ScenarioSpec>,
) -> Result<()> {
    ensure!(
        aiperf_core::config::model::workload_kind::authored_agentic_timing(&run.cfg),
        "--replay-engine trajectory replays a dag_jsonl dataset as agentic replay; author \
         timing_mode: agentic_replay on its profiling phase (or select an agentic scenario), or \
         omit --replay-engine to run the graph engine"
    );
    ensure!(
        dispatch_for_run(run) == aiperf_core::config::model::DispatchMode::Centralized,
        "agentic_replay requires centralized dispatch (runtime.dispatch = centralized)"
    );
    ensure!(
        !run.cfg.ignore_trace_delays,
        "--ignore-trace-delays is unsupported with dag_jsonl agentic_replay: lanes are \
         placed and paced by the authored turn timestamps and delays"
    );
    ensure!(
        !workload
            .phases
            .iter()
            .any(|phase| matches!(phase, PhaseSpec::FixedSchedule { .. })),
        "dag_jsonl agentic_replay cannot honor an authored fixed_schedule phase"
    );
    let authored = run.cfg.phases.as_deref().unwrap_or(&[]);
    // A scenario lock stamps every authored phase, so a mixed run is only
    // possible through explicit per-phase authoring.
    if authored.len() == workload.phases.len() {
        for (index, phase) in workload.phases.iter().enumerate() {
            if phase.common().is_warmup() {
                continue;
            }
            ensure!(
                authored[index]
                    .common
                    .timing_mode
                    .as_deref()
                    .is_none_or(|mode| mode.eq_ignore_ascii_case(AGENTIC_REPLAY)),
                "dag_jsonl agentic_replay cannot mix agentic and non-agentic profiling \
                 phases (phase {index})"
            );
        }
    }
    // Lane placement is the one policy step over the compiled metadata
    // (`select_dag_replay_lanes`). A scenario with loop rules places lanes on
    // its loop and recycles them along it, so a finite one-pass replay
    // contradicts it.
    if let Some(scenario) = scenario.filter(|spec| spec.loop_rules.is_some()) {
        ensure!(
            !run.cfg.finite_replay.unwrap_or(false),
            "scenario {:?} replays its dag_jsonl sessions on a loop and cannot run with \
             --finite-replay",
            scenario.name
        );
    }
    // Static: the source envelope and policy only, never the acquisition.
    let target = validate_dag_jsonl_replay_input(
        &workload.dataset,
        (
            run.cfg.trajectory_start_min_ratio,
            run.cfg.trajectory_start_max_ratio,
        ),
    )
    .context("validating the dag_jsonl agentic_replay dataset")?;
    cache_bust_target(target.as_deref())?;
    Ok(())
}

/// Statically refuse a run system prompt the default endpoint would drop, so
/// `config validate` agrees with preparation.
pub fn validate_dag_agentic_system_prompt(
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
) -> Result<()> {
    let system_prompt = dag_jsonl_replay_system_prompt(&workload.dataset)
        .context("validating the dag_jsonl agentic_replay dataset")?;
    admit_system_prompt(context, system_prompt.as_deref())
}

/// The compiled histories carry the run system prompt as a leading system
/// message, so an endpoint without a system role would drop it.
fn admit_system_prompt(context: &LoweringContext, system_prompt: Option<&str>) -> Result<()> {
    if system_prompt.is_none() {
        return Ok(());
    }
    let profile = context.default_endpoint_profile()?;
    let endpoint = context
        .endpoints()
        .prepare(&profile.endpoint_id, profile.config.clone())
        .context("preparing the default endpoint to admit the dag_jsonl system prompt")?;
    validate_system_prompt_endpoint(system_prompt, endpoint.descriptor())
}

/// Refuse a restore or distributed preparation route this lowering does not own.
pub fn refuse_prepared_corpus(route: &str) -> anyhow::Error {
    anyhow!(
        "dag_jsonl agentic_replay does not support {route}; it compiles the authored source in \
         the running process"
    )
}

fn cache_bust_target(name: Option<&str>) -> Result<CacheBustTarget> {
    // Absent means no marker, as in the oracle's `get_cache_bust_target`. A
    // scenario that requires busting stamps its target before execution.
    name.map_or(Ok(CacheBustTarget::None), |name| {
        serde_json::from_value(serde_json::Value::String(name.to_owned()))
            .with_context(|| format!("invalid dag_jsonl cache-bust target {name:?}"))
    })
}

/// Compile a `dag_jsonl` source with native preparation diagnostics.
pub fn lower_dag_agentic<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<(CanonicalWorkloadPlan<A, N>, Arc<dyn TextTokenizer>)> {
    lower_dag_agentic_with_diagnostics(
        run,
        context,
        workload,
        tokenizers,
        PreparationDiagnostics::Native,
    )
}

/// Compile the authored `dag_jsonl` source and bind it to AgenticReplay phases.
pub fn lower_dag_agentic_with_diagnostics<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    diagnostics: PreparationDiagnostics,
) -> Result<(CanonicalWorkloadPlan<A, N>, Arc<dyn TextTokenizer>)> {
    let scenario = run_scenario(run);
    validate_dag_agentic_run_with(run, workload, scenario.as_ref())?;
    let tokenizer = lower_workload_tokenizer(
        run,
        context.endpoints(),
        context.endpoint_profiles_slice(),
        &workload.tokenizer,
        tokenizers,
    )?;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        context.announce_configuration();
    }
    let endpoint_id = context.default_endpoint_profile()?.endpoint_id.clone();
    let mut publisher = DatasetLoadTimingPublisher::for_diagnostics(run, diagnostics);
    let outcome = (|| -> Result<_> {
        let tokenizer_impl = {
            let _load = publisher
                .recorder()
                .map(|timing| timing.span("tokenizer_load"));
            match diagnostics {
                PreparationDiagnostics::Native => context.load_spec_tokenizer(&tokenizer)?,
                PreparationDiagnostics::TimeFree => load_spec_tokenizer_unmeasured(&tokenizer)?,
            }
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("creating dag_jsonl preparation runtime")?;
        let dataset_input =
            dataset_input_for_preparation(context.source_overrides(), run, &workload.dataset)?;
        let replay = {
            let _acquire = publisher
                .recorder()
                .map(|timing| timing.span("dag_jsonl_acquire"));
            runtime.block_on(prepare_dag_jsonl_replay_input(
                &dataset_input,
                &context.dataset_acquisition(),
                Some(endpoint_id.as_str()),
            ))?
        };
        let cache_bust_target = cache_bust_target(replay.cache_bust_target.as_deref())?;
        let system_prompt = replay.system_prompt.as_deref();
        admit_system_prompt(context, system_prompt)?;
        let options = DagReplayOptions {
            cache_bust_target,
            system_prompt,
            ignore_eos: run
                .cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.extra.get("ignore_eos"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
                || scenario
                    .as_ref()
                    .is_some_and(|spec| spec.require_ignore_eos),
            delay_cap_ms: dag_jsonl_delay_cap_ms(&replay.input.load.options)
                .map_err(|error| anyhow!(error.0))?,
            root_limit: replay.input.root_limit,
        };
        let program = {
            let _load = publisher
                .recorder()
                .map(|timing| timing.span("dag_jsonl_load"));
            runtime
                .block_on(load_dag_jsonl_program(&replay.input.load))
                .map_err(|error| {
                    anyhow!("{}: {error}", replay.input.load.source.redacted_label())
                })?
        };
        let source = {
            let _compile = publisher
                .recorder()
                .map(|timing| timing.span("dag_jsonl_compile"));
            compile_dag_replay(&program, &options, tokenizer_impl.as_ref())?
        };
        drop(program);

        let (start_min_ratio, start_max_ratio) = materialized_trajectory_window(&run.cfg)?;
        let profiling = workload
            .phases
            .iter()
            .find(|phase| !phase.common().is_warmup())
            .ok_or_else(|| anyhow!("dag_jsonl agentic_replay requires a profiling phase"))?;
        let concurrency = profiling.concurrency().ok_or_else(|| {
            anyhow!(
                "agentic_replay requires --concurrency: it sets how many session trees stay live"
            )
        })?;
        ensure!(
            concurrency > 0,
            "agentic_replay concurrency must be at least 1"
        );
        let finite_replay = agentic_finite_replay_agreement(
            &workload.phases,
            run.cfg.finite_replay.unwrap_or(false),
        )?;
        let bounds = profiling.common();
        let sampleable_root_count = source
            .conversations
            .iter()
            .filter(|conversation| conversation.parent_conversation_id.is_none())
            .count() as u64;
        let lane_options = TrajectoryLaneOptions {
            concurrency,
            base_seed: run.random_seed.unwrap_or(0),
            start_min_ratio,
            start_max_ratio,
            allow_dataset_wrap: replay.allow_dataset_wrap.unwrap_or(false),
            cache_bust_enabled: cache_bust_target != CacheBustTarget::None,
            expected_num_sessions: bounds.sessions.and_then(|sessions| {
                sessions
                    .resolve(Some(sampleable_root_count))
                    .map(|sessions| i64::try_from(sessions).unwrap_or(i64::MAX))
            }),
            total_expected_requests: bounds
                .requests
                .map(|requests| i64::try_from(requests).unwrap_or(i64::MAX)),
            expected_duration_sec: bounds.duration,
            full_pass: bounds.sessions.is_some_and(PhaseSessions::is_all),
        };
        let loop_rules = scenario.as_ref().and_then(|spec| spec.loop_rules.as_ref());
        let lanes = select_dag_replay_lanes(
            &source.conversations,
            &lane_options,
            finite_replay,
            loop_rules,
        )?;
        if lanes.lanes.is_empty() {
            bail!(
                "dag_jsonl agentic_replay selected no lanes: no session tree is live at its sampled start"
            );
        }
        if lanes.lanes.len() < concurrency {
            tracing::warn!(
                lanes = lanes.lanes.len(),
                concurrency,
                "the sampler could not supply enough spawnable dag_jsonl roots; effective load is capped at the built lane count"
            );
        }
        let mut trees = crate::scheduling::agentic_tree::build_tree_specs(&source.conversations)?;
        // dag_jsonl members are ordered by their spawns and joins only; the
        // oracle infers no cross-stream predecessors from their timestamps.
        for tree in &mut trees {
            tree.replay_dependencies = false;
        }
        let agentic_trees = Arc::new(trees);
        let prepared = crate::input::dataset_input::PreparedDatasetInput {
            dataset: Arc::new(source.dataset),
            remote_provenance: replay.remote_provenance,
            resident_endpoint_binding: None,
            detected_input_format: None,
            random_seed: run.random_seed,
            default_output_tokens: replay.default_output_tokens,
            skip_inputs_json: true,
            cache_bust_target: None,
            // dag_jsonl histories are text-only: there are no media UUIDs to suffix.
            cache_bust_media_uuids: false,
            agentic_cache_bust_target: Some(cache_bust_target),
            agentic_trees,
            agentic_lanes: Arc::new(crate::scheduling::agentic_tree::AgenticLanePlan {
                lanes: lanes.lanes,
                recycle_roots: lanes.recycle_roots,
                sampler_draws: lanes.sampler_draws,
                loop_layout: lanes.loop_layout,
            }),
            warmup_handoff: crate::phase_decision::agentic_replay::new_warmup_handoff_carrier(),
            end_conversation_on_truncation: false,
        };
        Ok((prepared, tokenizer_impl))
    })();
    let (prepared, tokenizer_impl) = match outcome {
        Ok(loaded) => {
            publisher.succeeded();
            loaded
        }
        Err(error) => {
            publisher.note_failure(&error);
            return Err(error);
        }
    };
    drop(publisher);
    let plan = bind_agentic_replay_dataset(run, context, workload, tokenizer, prepared)?;
    Ok((plan, tokenizer_impl))
}
