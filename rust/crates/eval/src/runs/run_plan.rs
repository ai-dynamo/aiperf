// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The eval run's plan and run-directory contract, shared by the
//! native and external `aiperf eval run` drivers, the suite worker, reporting
//! and export: agent spec resolution from the `aiperf.eval/1` config, the
//! single-trial run-directory layout and its create-new, no-follow writers
//! (`plan.json`, `trial.json`, `records.jsonl`, `records/<profile>.jsonl`),
//! and the run clock identity every trial persists.

pub mod classification;
pub mod ownership;
pub mod terminal;
pub mod terminal_inputs;

use aiperf_core::digest::lower_hex;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

use crate::capture::run_config::{self, EvalRunConfig};
use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
use crate::model::wire::trial::clock::{TrialClock, TrialClockDomain};
use aiperf_core::clock::Clock;
use aiperf_core::fsio::artifact_file::create_new_writer;
use aiperf_core::fsio::artifact_file::finish_writer;
use aiperf_core::fsio::artifact_file::write_create_new;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::DelegationSpec;
use aiperf_core::model::agent::spec::SamplingSpec;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_results::records::writers::OutputsWallClock;
use aiperf_workloads::agent::presets;

/// The fixed task id of the instruction dataset (one task per run).
pub const INSTRUCTION_TASK_ID: &str = "instruction";

/// The repetition and trial ordinals of the single trial.
const REP_INDEX: u32 = 0;
const TRIAL_INDEX: u32 = 0;

/// The trial's model-retry jitter identity: the trial's repetition ordinal
/// and the trial ordinal within it. It joins the resolved spec's
/// `model_retry` seed so concurrent trials of one task — same run seed, same
/// instruction — draw independent backoff schedules instead of sleeping
/// identically and re-issuing in lockstep on a shared 429. The derivation
/// stays a pure function of stable run-plan inputs (run seed, task
/// instruction, trial identity), so identical inputs stay reproducible;
/// replay never consumes it — a replayed trial re-executes its recorded
/// trajectory rather than re-issuing live model calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelRetrySeedCoordinate {
    /// The repetition ordinal within the run.
    pub repetition_index: u32,
    /// The trial ordinal within the repetition.
    pub trial_index: u32,
}

/// Re-render only a native session's prompt with task-environment discoveries.
///
/// The authored task remains unchanged. Runtime limits, sampling, tool policy,
/// and the template definition identity remain those of the admitted spec;
/// the derived prompt is retained by the normal session trajectory.
pub fn with_prepared_instruction(
    spec: &std::sync::Arc<AgentSpec>,
    instruction: Option<&str>,
) -> Result<std::sync::Arc<AgentSpec>> {
    let Some(instruction) = instruction else {
        return Ok(spec.clone());
    };
    let AgentProgram::ToolLoop(program) = &spec.program;
    let rendered = presets::resolve(
        program.preset,
        spec.limits.model_calls.get(),
        instruction,
        program.delegation.is_some(),
    )
    .map_err(|_| anyhow!("rendering the prepared native task instruction failed"))?;
    let AgentProgram::ToolLoop(rendered) = &rendered.program;
    let mut prepared = spec.clone();
    let AgentProgram::ToolLoop(program) = &mut std::sync::Arc::make_mut(&mut prepared).program;
    program.prompt.task = rendered.prompt.task.clone();
    Ok(prepared)
}

/// Resolve the configured preset and apply the config's limits, sampling and
/// delegation policy. The definition digest covers the program (prompt, task,
/// tools — including the built-in `delegate` when delegation is enabled),
/// which limits and sampling do not change. `wall_budget` is a Harbor
/// trial's Agent budget; the trial lifecycle narrows the session's wall
/// limit to what remains of it once the environment is open.
///
/// This is the single-trial driver entry point: it resolves with the
/// run's fixed rep-0/trial-0 retry identity. The suite driver resolves per
/// trial through [`resolve_agent_spec_for_trial`] so concurrent
/// repetitions of one task draw independent retry-jitter schedules.
pub fn resolve_agent_spec(
    config: &EvalRunConfig,
    task: &str,
    wall_budget: Option<std::time::Duration>,
) -> Result<std::sync::Arc<AgentSpec>> {
    resolve_agent_spec_for_trial(
        config,
        task,
        wall_budget,
        ModelRetrySeedCoordinate {
            repetition_index: REP_INDEX,
            trial_index: TRIAL_INDEX,
        },
    )
}

/// [`resolve_agent_spec`] with the trial's explicit retry-jitter identity;
/// see [`ModelRetrySeedCoordinate`].
pub fn resolve_agent_spec_for_trial(
    config: &EvalRunConfig,
    task: &str,
    wall_budget: Option<std::time::Duration>,
    identity: ModelRetrySeedCoordinate,
) -> Result<std::sync::Arc<AgentSpec>> {
    let agent = config.agent.native()?;
    let preset: AgentPresetId = agent.preset.id();
    let mut spec = presets::resolve(preset, agent.model_calls, task, agent.delegation.is_some())
        .map_err(|error| anyhow!("resolving preset {}: {error}", agent.preset.name()))?;
    let spec_mut = std::sync::Arc::make_mut(&mut spec);
    spec_mut.sampling = SamplingSpec {
        temperature: agent.sampling.temperature,
        max_output_tokens: agent.sampling.max_output_tokens,
    };
    let run = config.run_or_default();
    spec_mut.model_retry = aiperf_core::model::agent::spec::ModelRetryPolicy {
        max_attempts: run.retry.model_call_max_attempts,
        // The trial identity joins the run seed and task so concurrent
        // trials of one task get independent jitter schedules (a pure
        // function of stable plan inputs; replay never consumes this seed).
        seed: aiperf_core::rng::derive_seed_parts(&[
            b"agent.model_retry\0",
            &run.seed.to_be_bytes(),
            task.as_bytes(),
            &identity.repetition_index.to_be_bytes(),
            &identity.trial_index.to_be_bytes(),
        ]),
    };
    if let Some(wall_seconds) = agent.limits.wall_time_seconds {
        let nanos = (wall_seconds * 1e9) as u64;
        spec_mut.limits.wall_time_ns = std::num::NonZeroU64::new(nanos.max(1));
    }
    if let Some(budget) = wall_budget {
        let nanos = u64::try_from(budget.as_nanos()).unwrap_or(u64::MAX);
        spec_mut.limits.wall_time_ns = std::num::NonZeroU64::new(nanos.max(1));
    }
    if let Some(timeout_seconds) = agent.limits.command_timeout_seconds {
        let nanos = (timeout_seconds * 1e9) as u64;
        spec_mut.limits.command_timeout_ns = std::num::NonZeroU64::new(nanos.max(1))
            .ok_or_else(|| anyhow!("agent.limits.command_timeout_seconds is out of range"))?;
    }
    if let Some(bytes) = agent.limits.response_allocation_bytes {
        spec_mut.limits.max_response_bytes = std::num::NonZeroU32::new(bytes)
            .ok_or_else(|| anyhow!("agent.limits.response_allocation_bytes must be positive"))?;
    }
    if let Some(context_tokens) = agent.limits.context_tokens {
        spec_mut.limits.context_tokens = std::num::NonZeroU32::new(context_tokens);
        // Context projection is an explicit policy, never an implicit
        // byte/history narrowing. The provider receives full history.
    }
    // Harbor terminus_2's summarization policy knobs (enable_summarize /
    // proactive_summarization_threshold): authored values override the
    // preset defaults; 0 disables the proactive trigger (Harbor's
    // documented semantic), which the nonzero core type expresses as absent.
    if let Some(enable) = agent.limits.enable_summarize {
        spec_mut.limits.enable_summarize = enable;
    }
    if let Some(threshold) = agent.limits.proactive_summarization_threshold {
        spec_mut.limits.proactive_summarization_threshold = std::num::NonZeroU32::new(threshold);
    }
    // Concurrency is an authored capability, not a free knob: the value reaches
    // the comparability key through the limits, so it is validated against the
    // harness's ceiling rather than silently clamped.
    if let Some(parallel) = agent.limits.max_parallel_tool_calls {
        let ceiling = aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
        let parallel = u8::try_from(parallel)
            .ok()
            .and_then(std::num::NonZeroU8::new)
            .filter(|value| usize::from(value.get()) <= ceiling)
            .ok_or_else(|| {
                anyhow!("agent.limits.max_parallel_tool_calls must be between 1 and {ceiling}")
            })?;
        spec_mut.limits.max_parallel_tool_calls = parallel;
    }
    if let Some(delegation) = agent.delegation {
        spec_mut.limits.children = ChildLimits {
            max_live: delegation.max_live,
            max_total: delegation.max_total,
            max_depth: delegation.max_depth,
        };
        // A child requests the root's resolved limits with its own model-call
        // budget; the runner grants the minimum of this and what the parent
        // has left (and one less delegation depth).
        let mut child_limits = spec_mut.limits.clone();
        child_limits.model_calls = std::num::NonZeroU32::new(delegation.child_model_calls)
            .ok_or_else(|| anyhow!("agent.delegation.child_model_calls must be positive"))?;
        let AgentProgram::ToolLoop(program) = &mut spec_mut.program;
        program.delegation = Some(DelegationSpec { child_limits });
    }
    Ok(spec)
}

/// Create the run directory tree with the eval run layout; the directory must
/// not already exist. The top level is created with one `create_dir` call, so
/// "fresh" is enforced atomically (no exists-then-create race, and an existing
/// symlink at the path fails the same way). Directory segments get umask
/// defaults; the enforcement lives at the files (create-new, no-follow, 0600)
/// and at the trajectory writer's descriptor-relative no-follow opens. The
/// profile id reaches here only after `validate()` proved it a single safe
/// path segment, so the joins below cannot escape the run directory.
pub fn create_run_directory(output_dir: &Path, profile_id: &str, task_id: &str) -> Result<PathBuf> {
    create_run_root(output_dir)?;
    let trials = output_dir
        .join("trials")
        .join(profile_id)
        .join(task_id)
        .join(format!("rep-{REP_INDEX}"));
    fs::create_dir_all(&trials)
        .with_context(|| format!("creating run directory {}", output_dir.display()))?;
    fs::create_dir(output_dir.join("records"))
        .with_context(|| format!("creating records directory under {}", output_dir.display()))?;
    Ok(output_dir.to_owned())
}

/// Exclusively creates a fresh run root without creating trial directories.
/// Operator-selected parent paths retain the ordinary run-directory semantics.
pub fn create_run_root(output_dir: &Path) -> Result<()> {
    if let Some(parent) = output_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating parents of {}", output_dir.display()))?;
    }
    fs::create_dir(output_dir).with_context(|| {
        format!(
            "eval run output directory {} must not already exist",
            output_dir.display()
        )
    })?;
    crate::model::wire::log_target::notify_run_dir_created(output_dir);
    Ok(())
}

/// The trial's directory (`trials/<profile>/<task>/rep-0/trial-0`),
/// created absolute for the no-follow trajectory writer.
pub fn trial_directory(run_dir: &Path, profile_id: &str, task_id: &str) -> Result<PathBuf> {
    let dir = run_dir
        .join("trials")
        .join(profile_id)
        .join(task_id)
        .join(format!("rep-{REP_INDEX}"))
        .join(format!("trial-{TRIAL_INDEX}"));
    fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
    dir.canonicalize()
        .with_context(|| format!("resolving {}", dir.display()))
}

/// Project one endpoint profile's Protected plan metadata, keyed by its id.
/// Credential/header environment references remain names; no secret is read.
pub fn endpoint_profiles_metadata(
    profile_id: &str,
    profile: &crate::runs::run_plan::run_config::EndpointProfileConfig,
) -> Value {
    let mut profiles = serde_json::json!({
        profile_id: {
            "type": profile.endpoint_id, "urls": profile.urls,
            "model": profile.model, "streaming": profile.streaming,
            "api_key_env": profile.api_key_env,
            "headers_env": profile.headers_env,
            "path": profile.path,
            "use_legacy_max_tokens": profile.use_legacy_max_tokens,
        }
    });
    if let Some(auth_type) = profile.auth_type {
        profiles[profile_id]["auth_type"] = serde_json::json!(auth_type);
    }
    if let Some(variable) = &profile.bearer_token_env {
        profiles[profile_id]["bearer_token_env"] = Value::String(variable.clone());
    }
    profiles
}

/// Mints a new nonsecret terminal nonce independently of the report hash key.
/// Entropy failure refuses before run publication or provider effects.
pub fn mint_terminal_run_nonce()
-> Result<crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce> {
    Ok(TerminalRunNonce::from_bytes(random_32(
        "the OS RNG could not mint the terminal run nonce",
    )?))
}

fn random_32(failure: &'static str) -> Result<[u8; 32]> {
    random_32_with(failure, |key| {
        use rand::TryRngCore as _;
        rand::rngs::OsRng.try_fill_bytes(key)
    })
}

fn random_32_with<E>(
    failure: &'static str,
    fill: impl FnOnce(&mut [u8; 32]) -> std::result::Result<(), E>,
) -> Result<[u8; 32]> {
    let mut key = [0u8; 32];
    fill(&mut key).map_err(|_| anyhow!(failure))?;
    Ok(key)
}

#[cfg(test)]
mod terminal_nonce_tests {
    use super::*;
    #[test]
    fn terminal_nonce_entropy_is_single_use_and_failure_is_content_free() {
        let mut calls = 0;
        let bytes = random_32_with("nonce unavailable", |bytes| {
            calls += 1;
            *bytes = [7; 32];
            Ok::<_, ()>(())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(bytes, [7; 32]);
        let error = random_32_with("nonce unavailable", |bytes| {
            *bytes = [9; 32];
            Err("private entropy diagnostic")
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "nonce unavailable");
    }
}

/// Write the common plan with explicit endpoint metadata (empty for command-only).
pub fn write_task_plan(
    run_dir: &Path,
    schema: &str,
    endpoint_profiles: Value,
    dataset: Value,
    agent: Value,
    capture: Option<&crate::runs::run_plan::run_config::CaptureConfig>,
    runtime: Option<Value>,
) -> Result<()> {
    let has_task = dataset.get("kind").and_then(Value::as_str) != Some("instruction");
    match schema {
        crate::runs::run_plan::run_config::EVAL_SCHEMA_ID if runtime.is_none() => {}
        crate::runs::run_plan::run_config::EVAL_SCHEMA_V2_ID if runtime.is_some() == has_task => {}
        _ => return Err(anyhow!("plan schema and task runtime disclosure disagree")),
    }
    // 32 OS-RNG bytes, generated by `eval run` and stored only here; `eval
    // report`/`eval compare` read it back for the private-id hash.
    let key = random_32("the OS RNG could not mint the report hash key")?;
    let mut plan = serde_json::json!({
        "schema": schema,
        "dataset": dataset,
        "endpoint_profiles": endpoint_profiles,
        "agent": agent,
        "run": { "repetitions": 1, "order": "serial", "workers": 1 },
        "report_hash_key": lower_hex(&key),
        "aiperf": env!("CARGO_PKG_VERSION"),
    });
    if let Some(runtime) = runtime {
        plan["runtime"] = runtime;
    }
    if let Some(capture) = capture {
        plan["capture"] = serde_json::to_value(capture)?;
    }
    if let Some(source) = plan["agent"].get("token_source").cloned() {
        plan["token_source"] = source;
    }
    write_create_new(
        &run_dir.join("plan.json"),
        &serde_json::to_vec_pretty(&plan)?,
    )
}

/// Write the trial's `records.jsonl` (create-new, no-follow, fsync) from the
/// finalized capture.
pub fn write_trial_records(
    trial_dir: &Path,
    records: &[aiperf_core::model::metrics::captured::CapturedRecord],
    metrics_config: &MetricsConfig,
) -> Result<()> {
    let path = trial_dir.join("records.jsonl");
    let mut writer = create_new_writer(&path)?;
    for record in records {
        aiperf_results::records::writers::write_suite_record_jsonl_row(
            &mut writer,
            record,
            metrics_config,
            false,
            &OutputsWallClock::Virtual,
        )?;
    }
    finish_writer(writer, &path)
}

/// The UTC-anchor uncertainty budget for the run-open capture: one
/// millisecond, the same budget the listener ingest accepts.
const TRIAL_CLOCK_MAX_UNCERTAINTY_NS: i64 = 1_000_000;
/// Bracket retries at run open, so one preempted read on a loaded host does
/// not lose the run's anchor (the listener ingest retries the same way).
const TRIAL_CLOCK_ANCHOR_TRIALS: u32 = 8;

/// Capture the run clock's identity once, at run open. Never fails: a real
/// clock whose bracket never meets the budget persists `domain: "real"`
/// without an anchor (a warning names the loss), and a virtual clock persists
/// `domain: "virtual"`. Either way, consumers that need the anchor fail
/// closed without it.
pub fn capture_trial_clock(clock: &Rc<dyn Clock>) -> TrialClock {
    if clock.is_virtual() {
        return TrialClock {
            domain: TrialClockDomain::Virtual,
            utc_anchor: None,
        };
    }
    let mut last = None;
    for _ in 0..TRIAL_CLOCK_ANCHOR_TRIALS {
        match clock.capture_utc_anchor(None, TRIAL_CLOCK_MAX_UNCERTAINTY_NS) {
            Ok(anchor) => {
                return TrialClock {
                    domain: TrialClockDomain::Real,
                    utc_anchor: Some(anchor),
                };
            }
            Err(error) => last = Some(error),
        }
    }
    tracing::warn!(
        error = %last.map_or_else(|| "no trial".to_owned(), |error| error.to_string()),
        "the run clock's UTC anchor could not be captured; \
         trials record domain real without an anchor"
    );
    TrialClock {
        domain: TrialClockDomain::Real,
        utc_anchor: None,
    }
}

/// Write the trial's `trial.json`: the terminal outcome the classifier
/// consumes (the seed form of the `aiperf.eval.trial/1` schema, plus the
/// Harbor lifecycle fields in `extra`). `outcome` is
/// absent when no native Agent outcome exists, including external work.
/// `clock` is captured once at run open ([`capture_trial_clock`]).
pub fn write_trial_json(
    trial_dir: &Path,
    task_id: &str,
    outcome: Option<&aiperf_core::model::agent::trajectory::AgentOutcome>,
    clock: &TrialClock,
    extra: serde_json::Map<String, Value>,
) -> Result<()> {
    write_create_new(
        &trial_dir.join("trial.json"),
        &trial_json_bytes(task_id, outcome, clock, extra)?,
    )
}

/// Writes the same raw outcome under held directory custody and syncs its parent.
pub fn write_trial_json_at(
    trial_dir: &std::fs::File,
    task_id: &str,
    outcome: Option<&aiperf_core::model::agent::trajectory::AgentOutcome>,
    clock: &TrialClock,
    extra: serde_json::Map<String, Value>,
) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (trial_dir, task_id, outcome, clock, extra);
        Err(anyhow!("descriptor-relative trial output is unavailable"))
    }
    #[cfg(unix)]
    {
        aiperf_core::fsio::artifact_file::write_create_new_at(
            trial_dir,
            "trial.json",
            &trial_json_bytes(task_id, outcome, clock, extra)?,
        )?;
        trial_dir
            .sync_all()
            .context("syncing trial output directory")
    }
}
/// Publishes one complete original terminal result under held create-new custody.
/// Internal shape/disposition and serialization are checked before any leaf is created.
pub fn write_terminal_trial_json_at(
    trial_dir: &std::fs::File,
    record: &crate::execution::contracts::terminal_result::TerminalTrialRecord,
) -> Result<()> {
    record.validate()?;
    if record.completion.is_none() {
        return Err(anyhow!(
            "original terminal publication requires a recorded command disposition"
        ));
    }
    let bytes = serde_json::to_vec_pretty(record)?;

    #[cfg(not(unix))]
    {
        let _ = (trial_dir, bytes);
        Err(anyhow!("descriptor-relative trial output is unavailable"))
    }
    #[cfg(unix)]
    {
        aiperf_core::fsio::artifact_file::write_create_new_at(trial_dir, "trial.json", &bytes)?;
        trial_dir
            .sync_all()
            .context("syncing trial output directory")
    }
}

fn trial_json_bytes(
    task_id: &str,
    outcome: Option<&aiperf_core::model::agent::trajectory::AgentOutcome>,
    clock: &TrialClock,
    extra: serde_json::Map<String, Value>,
) -> Result<Vec<u8>> {
    let mut trial = serde_json::json!({
        "task_id": task_id,
        "repetition_index": REP_INDEX,
        "trial_index": TRIAL_INDEX,
        "stop": Value::Null,
        "counters": Value::Null,
        "ledger": Value::Null,
        "trajectory": Value::Null,
        "clock": serde_json::to_value(clock)?,
    });
    if let Some(outcome) = outcome {
        trial["stop"] = serde_json::to_value(outcome.stop)?;
        trial["counters"] = serde_json::to_value(outcome.counters)?;
        trial["ledger"] = serde_json::json!({
            "wall_time_ns": outcome.ledger.wall_time_ns,
            "queue_ns": outcome.ledger.queue_ns,
            "provision_ns": outcome.ledger.provision_ns,
            "backoff_ns": outcome.ledger.backoff_ns,
            "sink_ns": outcome.ledger.sink_ns,
        });
        trial["trajectory"] = outcome
            .trajectory
            .as_ref()
            .map(|reference| {
                serde_json::json!({
                    "sha256": reference.sha256,
                    "records": reference.records,
                })
            })
            .unwrap_or(Value::Null);
    }
    if let Some(object) = trial.as_object_mut() {
        object.extend(extra);
    }
    Ok(serde_json::to_vec_pretty(&trial)?)
}

/// Assemble `records/<profile>.jsonl` from the finished trial: the standard
/// record rows plus the run-directory fields (`task_id`, `repetition_index`,
/// `trial_index`, `agent_path`), in journal order (the single trial).
pub fn assemble_profile_records(
    run_dir: &Path,
    profile_id: &str,
    task_id: &str,
    records: &[aiperf_core::model::metrics::captured::CapturedRecord],
    metrics_config: &MetricsConfig,
) -> Result<()> {
    let path = run_dir.join("records").join(format!("{profile_id}.jsonl"));
    let mut writer = create_new_writer(&path)?;
    for record in records {
        let mut row = Vec::new();
        aiperf_results::records::writers::write_suite_record_jsonl_row(
            &mut row,
            record,
            metrics_config,
            false,
            &OutputsWallClock::Virtual,
        )?;
        // Augment the owner's projection at the envelope level; the row shape
        // itself is never re-projected here.
        let mut value: serde_json::Value = serde_json::from_slice(&row)?;
        let object = value
            .as_object_mut()
            .ok_or_else(|| anyhow!("record row is not a JSON object"))?;
        object.insert("task_id".to_owned(), Value::String(task_id.to_owned()));
        object.insert("repetition_index".to_owned(), Value::from(REP_INDEX));
        object.insert("trial_index".to_owned(), Value::from(TRIAL_INDEX));
        object.insert(
            "agent_path".to_owned(),
            Value::String(record.x_correlation_id.clone()),
        );
        serde_json::to_writer(&mut writer, &value)?;
        writer.write_all(b"\n")?;
    }
    finish_writer(writer, &path)
}

#[cfg(test)]
mod openlab_controls_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_config() -> EvalRunConfig {
        serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "instruction", "instruction": "Call echo twice, then submit." },
            "endpoint_profiles": {
                "echo": { "urls": ["http://127.0.0.1:8000/v1"], "model": "m", "streaming": true }
            },
            "agent": {
                "kind": "native",
                "preset": "echo",
                "limits": { "model_calls": 4 },
                "sampling": { "temperature": 0.0, "max_output_tokens": 128 }
            }
        }))
        .expect("the document parses")
    }

    #[test]
    fn retry_seed_spreads_across_trial_identities_and_stays_deterministic() {
        let config = echo_config();
        let identity = |repetition, trial_index| ModelRetrySeedCoordinate {
            repetition_index: repetition,
            trial_index,
        };
        let seed_of = |identity: ModelRetrySeedCoordinate, task: &str| {
            resolve_agent_spec_for_trial(&config, task, None, identity)
                .expect("the spec resolves")
                .model_retry
                .seed
        };
        // Identical inputs reproduce the same schedule.
        assert_eq!(
            seed_of(identity(1, 0), "task"),
            seed_of(identity(1, 0), "task")
        );
        // Concurrent trials of one task (distinct repetitions, and a retry
        // trial within one repetition) draw distinct jitter seeds.
        let seeds: std::collections::BTreeSet<u64> = [
            identity(0, 0),
            identity(1, 0),
            identity(2, 0),
            identity(0, 1),
        ]
        .into_iter()
        .map(|identity| seed_of(identity, "task"))
        .collect();
        assert_eq!(seeds.len(), 4, "trial identities must spread the seed");
        // The task text stays part of the derivation.
        assert_ne!(
            seed_of(identity(0, 0), "task"),
            seed_of(identity(0, 0), "other")
        );
        // The single-trial driver resolves with the fixed rep-0/trial-0
        // identity.
        assert_eq!(
            resolve_agent_spec(&config, "task", None)
                .expect("the spec resolves")
                .model_retry
                .seed,
            seed_of(identity(0, 0), "task")
        );
    }

    #[test]
    fn no_prepared_material_keeps_the_admitted_spec_and_arc_identity() {
        let spec = presets::resolve(AgentPresetId::AiperfShellV1, 123, "authored", false).unwrap();
        let prepared = with_prepared_instruction(&spec, None).unwrap();
        assert!(std::sync::Arc::ptr_eq(&spec, &prepared));
        assert_eq!(prepared, spec);
    }

    #[test]
    fn prepared_material_reaches_final_model_prompt_without_changing_other_policy() {
        let mut spec = presets::resolve(
            AgentPresetId::AiperfShellEditorV1,
            123,
            "authored source stays original",
            false,
        )
        .unwrap();
        std::sync::Arc::make_mut(&mut spec).sampling.temperature = Some(0.25);
        let original = spec.clone();
        let instruction = "authored source stays original\n\nMCP Servers:\n\
The following MCP servers are available for this task.\n\
- docs: sse transport, url: http://task-docs/sse\n\n\
<available_skills>\n  <skill>\n    <name>repair</name>\n    \
<description>Repair source</description>\n    \
<location>/task/skills/repair/SKILL.md</location>\n  </skill>\n</available_skills>";
        let prepared = with_prepared_instruction(&spec, Some(instruction)).unwrap();
        let AgentProgram::ToolLoop(program) = &prepared.program;
        assert!(program.prompt.task.contains(instruction));
        assert!(
            program.prompt.task.find("MCP Servers:").unwrap()
                < program.prompt.task.find("<available_skills>").unwrap()
        );
        let AgentProgram::ToolLoop(original_program) = &original.program;
        assert!(!original_program.prompt.task.contains("MCP Servers:"));
        let mut expected = (*original).clone();
        let AgentProgram::ToolLoop(expected_program) = &mut expected.program;
        expected_program.prompt = program.prompt.clone();
        assert_eq!(*prepared, expected);
        assert!(!std::sync::Arc::ptr_eq(&original, &prepared));
    }

    #[test]
    fn endpoint_metadata_preserves_exact_fields_and_auth_environment_references() {
        let profile: run_config::EndpointProfileConfig = serde_json::from_value(serde_json::json!({
            "type":"messages", "urls":["https://model.example/v1"], "model":"model-id", "streaming":true,
            "api_key_env":"PATH", "auth_type":"bearer", "bearer_token_env":"HOME",
            "headers_env":{"x-provider-key":"PATH"}, "path":"/messages", "use_legacy_max_tokens":true,
            "extra":{"not_plan_metadata":"omitted"}, "concurrency":3
        })).unwrap();
        let projection = endpoint_profiles_metadata("endpoint", &profile);
        assert_eq!(
            projection,
            serde_json::json!({"endpoint":{
                "type":"messages", "urls":["https://model.example/v1"], "model":"model-id", "streaming":true,
                "api_key_env":"PATH", "auth_type":"bearer", "bearer_token_env":"HOME",
                "headers_env":{"x-provider-key":"PATH"}, "path":"/messages", "use_legacy_max_tokens":true
            }})
        );
        let minimal: run_config::EndpointProfileConfig =
            serde_json::from_value(serde_json::json!({
                "urls":["https://model.example/v1"], "model":"model-id", "streaming":true
            }))
            .unwrap();
        assert_eq!(
            endpoint_profiles_metadata("endpoint", &minimal),
            serde_json::json!({"endpoint":{
                "type":"chat", "urls":["https://model.example/v1"], "model":"model-id", "streaming":true,
                "api_key_env":null, "headers_env":{}, "path":null, "use_legacy_max_tokens":false
            }})
        );
    }

    #[cfg(unix)]
    #[test]
    fn held_trial_json_matches_path_bytes_after_directory_replacement() {
        let virtual_clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let captured = capture_trial_clock(&virtual_clock);
        let path = tempfile::tempdir().unwrap();
        let run_dir = tempfile::tempdir().unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_directory_no_follow(run_dir.path()).unwrap();
        let relocation = tempfile::tempdir().unwrap();
        let held = relocation.path().join("original-trial");
        std::fs::rename(run_dir.path(), &held).unwrap();
        std::fs::create_dir(run_dir.path()).unwrap();
        let extra = serde_json::json!({"agent_kind":"external", "capture":"missing", "model_metrics":"absent"}).as_object().unwrap().clone();
        write_trial_json(path.path(), "example/task", None, &captured, extra.clone()).unwrap();
        write_trial_json_at(&directory, "example/task", None, &captured, extra.clone()).unwrap();
        let original = std::fs::read(path.path().join("trial.json")).unwrap();
        let actual = std::fs::read(held.join("trial.json")).unwrap();
        assert_eq!(actual, original);
        let document: Value = serde_json::from_slice(&actual).unwrap();
        assert_eq!(document["task_id"], "example/task");
        assert_eq!(document["capture"], "missing");
        assert_eq!(document["model_metrics"], "absent");
        for field in ["stop", "counters", "ledger", "trajectory"] {
            assert_eq!(document.get(field), Some(&Value::Null));
        }
        assert!(!run_dir.path().join("trial.json").exists());
        assert!(write_trial_json_at(&directory, "example/task", None, &captured, extra).is_err());
        assert_eq!(std::fs::read(held.join("trial.json")).unwrap(), original);
    }
}
