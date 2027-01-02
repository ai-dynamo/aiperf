// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Injected protocol-v2 composition root for one runner process.
//!
//! The stock binary and statically linked custom distributions use the same
//! coordinator. Concrete registries meet here exactly once; transport/workload
//! pair adapters receive only the frozen [`RunContext`] and their own
//! validated configuration.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::runtime::extensions::{AIPerfRegistry, AIPerfRegistryFactory};
use crate::runtime::report::finalize_and_write_native_report_json;
use aiperf_core::model::report::oracle_log::records::ExportingAllRecords;
use aiperf_core::model::report::oracle_log::records::ProcessingRecordsResults;
use aiperf_core::model::report::oracle_log::records::RecordsProcessed;
use aiperf_core::model::report::report_output::ReportRunMetadata;
use aiperf_core::model::report::report_output::ReportSeedReplayScope;
#[cfg(test)]
use aiperf_core::model::report::report_output::ReportStats;
#[cfg(test)]
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_view::classify_request_outcome;
use aiperf_results::report::io::distribution_identity::DistributionIdentity;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

use crate::kernel::event_writer::Sequencer;
use crate::kernel::prepared_run::PreparedRunOutcome;
use crate::runtime::application::{EnvelopeV2, OperationV2};
use crate::runtime::execution_factories::ExecutionFactories;
use crate::runtime::registry::{
    PreparedRunCommit, PreparedRunReceipt, PreparedRunTransaction, RunContext,
};
use aiperf_core::endpoints::profile_validation::{
    ValidatedEndpointProfileV2, validate_endpoint_profiles_v2,
};
use aiperf_core::model::exchange::redact::redact_diagnostic;
use aiperf_core::protocol::protocol_dto::Catalog;
use aiperf_core::protocol::runner_v2::{
    DeferredCheckV2, DiagnosticV2, FailureStageV2, NO_PROFILE_RESULTS_METADATA, PROTOCOL_V2,
    RunEventKindV2, RunOutcomeV2, RunTerminalV2, RunValidationV2, ValidationCompletenessV2,
};
use aiperf_core::protocol::sidecar_input::SidecarInputAdapterResolver;
use aiperf_workloads::dataset::loaders::format_resolution::{
    DatasetFormatResolution, resolve_dataset_formats_for_static_admission,
};
use aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver;
use aiperf_workloads::input::graph_input::GraphInputAdapterResolver;
use aiperf_workloads::input::prepared_source::PreparedSourceOverrides;
use aiperf_workloads::prepared_run::PreparedRunFailure;
use aiperf_workloads::static_validation::RunRole;
use {
    aiperf_core::model::report::run_export::export_for_run,
    aiperf_core::model::report::run_export::export_for_run_with_authored_seed,
    aiperf_workloads::input::execution_input::sidecars_for_run,
};

/// Resolve the run-owned directory shared by live and final exporters.
///
/// `AIPERF_EXPORT_SUBDIR` is a test/parity redirect, but it must not create a
/// second exporter identity namespace: live MLflow metadata and final MLflow
/// lookup both use this one result.
pub(crate) fn export_artifact_dir(artifact_dir: &Path) -> PathBuf {
    match std::env::var("AIPERF_EXPORT_SUBDIR") {
        Ok(subdir) if !subdir.is_empty() => artifact_dir.join(subdir),
        _ => artifact_dir.to_path_buf(),
    }
}

/// Benchmark-only sub-phase timing for [`Coordinator::validate_run_static`].
///
/// The CLI-boundary benchmark needs to attribute the cold admission interval to
/// the individual checks it runs. Recording into a thread-local log keeps the
/// production path unchanged: with the `bench-support` feature off,
/// [`bench_phase!`] expands to its body alone.
#[cfg(feature = "bench-support")]
pub mod bench_phases {
    use std::cell::RefCell;
    use std::sync::OnceLock;

    /// One recorded sub-phase: name, nanoseconds, allocation count, bytes.
    pub type Sample = (&'static str, u128, u64, u64);

    /// Reads `(allocation_count, allocated_bytes)` from the bench's global
    /// allocator. The bench installs it; without one the deltas are zero.
    type AllocReader = fn() -> (u64, u64);

    static READER: OnceLock<AllocReader> = OnceLock::new();

    thread_local! {
        static LOG: RefCell<Vec<Sample>> = const { RefCell::new(Vec::new()) };
    }

    /// Install the bench's allocation counter.
    pub fn set_alloc_reader(reader: AllocReader) {
        let _ = READER.set(reader);
    }

    /// Read the installed allocation counter, or zeroes when none is set.
    pub fn alloc_reading() -> (u64, u64) {
        READER.get().map(|reader| reader()).unwrap_or((0, 0))
    }

    /// Drop every recorded sub-phase sample.
    pub fn reset() {
        LOG.with(|log| log.borrow_mut().clear());
    }

    /// Append one sub-phase sample.
    pub fn record(name: &'static str, nanoseconds: u128, allocations: u64, bytes: u64) {
        LOG.with(|log| {
            log.borrow_mut()
                .push((name, nanoseconds, allocations, bytes))
        });
    }

    /// Take every recorded sample, oldest first, leaving the log empty.
    pub fn take() -> Vec<Sample> {
        LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
    }

    /// Time one closure and record it as a named sub-phase, returning its output.
    ///
    /// Bench callers use this for phases they drive directly instead of through
    /// an instrumented production path.
    pub fn record_wall<T>(name: &'static str, body: impl FnOnce() -> T) -> T {
        let alloc_before = alloc_reading();
        let started = std::time::Instant::now();
        let out = body();
        let elapsed = started.elapsed().as_nanos();
        let alloc_after = alloc_reading();
        record(
            name,
            elapsed,
            alloc_after.0.saturating_sub(alloc_before.0),
            alloc_after.1.saturating_sub(alloc_before.1),
        );
        out
    }
}

/// Time one sub-phase of static admission when `bench-support` is enabled.
#[cfg(feature = "bench-support")]
macro_rules! bench_phase {
    ($name:literal, $body:expr) => {{
        let __bench_alloc_before = $crate::runtime::coordinator::bench_phases::alloc_reading();
        let __bench_started = std::time::Instant::now();
        let __bench_out = $body;
        let __bench_elapsed = __bench_started.elapsed().as_nanos();
        let __bench_alloc_after = $crate::runtime::coordinator::bench_phases::alloc_reading();
        $crate::runtime::coordinator::bench_phases::record(
            $name,
            __bench_elapsed,
            __bench_alloc_after.0.saturating_sub(__bench_alloc_before.0),
            __bench_alloc_after.1.saturating_sub(__bench_alloc_before.1),
        );
        __bench_out
    }};
}

/// Run one sub-phase of static admission unchanged when `bench-support` is off.
#[cfg(not(feature = "bench-support"))]
macro_rules! bench_phase {
    ($name:literal, $body:expr) => {
        $body
    };
}

/// Construct the shared local-Mooncake violation for an AgentX loader.
fn agentx_mooncake_violation(
    spec: &aiperf_workloads::agentx::scenario::ScenarioSpec,
    loader: Option<&str>,
) -> Option<aiperf_workloads::agentx::scenario::ScenarioViolation> {
    (aiperf_core::model::report::agentx_provenance::is_agentx_scenario(&spec.name)
        && loader == Some(aiperf_workloads::agentx::scenario::MOONCAKE_TRACE_LOADER))
    .then(|| aiperf_workloads::agentx::scenario::local_mooncake_trace_violation(spec))
}

pub(crate) fn validate_effective_scenario_locks(
    cfg: &aiperf_core::config::model::config::BenchmarkConfig,
) -> Result<()> {
    check_effective_scenario_locks(cfg, cfg.unsafe_override, None)
}

/// Check generic locks with their normal admission diagnostics, or collect every
/// bypassable violation's stable field name for the final scenario verdict.
/// Non-bypassable guards remain errors in either mode.
fn check_effective_scenario_locks(
    cfg: &aiperf_core::config::model::config::BenchmarkConfig,
    unsafe_override: bool,
    mut invalid_reasons: Option<&mut Vec<String>>,
) -> Result<()> {
    macro_rules! lock_violation {
        ($flag:expr, $($message:tt)*) => {
            if let Some(reasons) = invalid_reasons.as_deref_mut() {
                let flag: &str = $flag;
                if !reasons.iter().any(|reason| reason == flag) {
                    reasons.push(flag.to_owned());
                }
            } else {
                bail!($($message)*);
            }
        };
    }
    use aiperf_core::config::model::dataset::{CacheBustTarget, Dataset};
    use aiperf_core::config::model::phase::{PhaseRole, infer_phase_role};
    use aiperf_core::config::model::transport::Transport;

    let Some(scenario_name) = cfg.scenario.as_deref() else {
        return Ok(());
    };
    let spec = aiperf_workloads::agentx::scenario::get_scenario(scenario_name)
        .ok_or_else(|| anyhow::anyhow!("unknown scenario {scenario_name:?}"))?;
    // Scenario defaulting stamps the scenario's timing_mode, and the locks
    // below hold, only the phases the exact, case-sensitive role inference
    // recognises as profiling (oracle parity). A kindless non-canonical phase
    // beside them still executes as profiling, unstamped and unlocked, so it
    // is refused by name. This is not an ordinary scenario conflict:
    // `unsafe_override` would admit an unmeasured escape from the scenario
    // rather than a labelled non-comparable variant of it, so the refusal
    // precedes the bypass.
    if let Some(phase) = cfg.phases.as_deref().into_iter().flatten().find(|phase| {
        aiperf_core::config::model::phase::is_unrecognised_profiling_phase(
            &phase.common.name,
            phase.common.kind,
            phase.common.exclude_from_results,
        )
    }) {
        bail!(
            "Phase '{}' has no kind and is not the canonical 'profiling' phase, so it resolves \
             to the profiling role outside scenario {scenario_name:?}'s timing_mode={} lock; \
             the scenario's timing applies to the profiling phase; set `kind: profiling`, or \
             set `exclude_from_results: true` if it is meant as warmup",
            phase.common.name,
            spec.timing_mode
        );
    }
    let endpoint = cfg
        .endpoint
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("scenario {scenario_name:?} requires an endpoint"))?;
    if cfg.agentx_fast {
        ensure!(
            scenario_name == "inferencex-agentx-mvp",
            "agentx_fast requires scenario=\"inferencex-agentx-mvp\""
        );
        ensure!(
            cfg.accuracy.is_none(),
            "agentx_fast applies only to AgentX throughput, not evals"
        );
        let mut profiling_seen = false;
        for phase in cfg.phases.as_deref().into_iter().flatten().filter(|phase| {
            matches!(
                infer_phase_role(&phase.common.name, phase.common.kind),
                Some(PhaseRole::Profiling)
            )
        }) {
            profiling_seen = true;
            ensure!(
                phase.common.duration
                    == Some(
                        aiperf_workloads::agentx::scenario::AGENTX_FAST_PROFILE_DURATION_SECONDS
                    ),
                "agentx_fast requires profiling duration={}s",
                aiperf_workloads::agentx::scenario::AGENTX_FAST_PROFILE_DURATION_SECONDS
            );
            ensure!(
                phase.common.warmup_requests_per_lane
                    == Some(
                        aiperf_workloads::agentx::scenario::AGENTX_FAST_WARMUP_REQUESTS_PER_LANE
                    ),
                "agentx_fast requires warmup_requests_per_lane={}",
                aiperf_workloads::agentx::scenario::AGENTX_FAST_WARMUP_REQUESTS_PER_LANE
            );
        }
        ensure!(profiling_seen, "agentx_fast requires a profiling phase");
    }
    if spec.recorded_agent.is_some() {
        let virtual_clock = cfg
            .transport
            .as_ref()
            .is_some_and(|transport| match transport {
                Transport::DryRun(_) => true,
                Transport::Http
                | Transport::SageMaker
                | Transport::Grpc
                | Transport::Websocket(_)
                | Transport::Plugin { .. } => false,
            });
        if virtual_clock {
            bail!("recorded-agent-default tools cannot run on a virtual clock");
        }
        let resume = cfg
            .datasets
            .as_deref()
            .and_then(|datasets| datasets.first())
            .and_then(|dataset| match dataset {
                Dataset::File(dataset) => dataset.graph.as_ref(),
                Dataset::Synthetic(_) | Dataset::Public(_) | Dataset::AgentTasks(_) => None,
            })
            .is_some_and(|graph| graph.resume);
        let worker_groups = cfg
            .runtime
            .as_ref()
            .map_or(1, |runtime| runtime.worker_groups);
        if resume && worker_groups > 1 {
            bail!("recorded-agent-default resume does not support worker_groups > 1");
        }
        if !unsafe_override && !endpoint.use_server_token_count {
            lock_violation!(
                "endpoint.use_server_token_count",
                "recorded-agent-default requires endpoint.use_server_token_count=true"
            );
        }
    }
    let dataset = cfg.datasets.as_ref().and_then(|datasets| datasets.first());
    let loader = dataset.and_then(|dataset| match dataset {
        Dataset::Synthetic(_) => None,
        Dataset::File(dataset) => dataset.format.as_deref(),
        Dataset::Public(dataset) => Some(dataset.name.as_str()),
        Dataset::AgentTasks(_) => None,
    });
    // The direct wire preserves final state but not authored/default provenance;
    // unsafe_override can bypass ordinary scenario conflicts only after the
    // non-bypassable recorded-agent guards above have been checked.
    if unsafe_override {
        if let Some(violation) = agentx_mooncake_violation(&spec, loader) {
            tracing::warn!(
                scenario = %spec.name,
                flag = %violation.flag,
                current_value = %violation.current_value,
                required_value = %violation.required_value,
                "{violation}"
            );
        }
        return Ok(());
    }
    if spec.require_streaming && !endpoint.streaming {
        lock_violation!(
            "endpoint.streaming",
            "scenario {scenario_name:?} requires endpoint.streaming=true"
        );
    }
    if spec.forbid_ignore_trace_delays && cfg.ignore_trace_delays {
        lock_violation!(
            "ignore_trace_delays",
            "scenario {scenario_name:?} requires ignore_trace_delays=false"
        );
    }

    let inter_turn_delay_cap = dataset.and_then(|dataset| match dataset {
        Dataset::File(dataset) => dataset.options.get("inter_turn_delay_cap_seconds"),
        Dataset::Public(dataset) => dataset.options.get("inter_turn_delay_cap_seconds"),
        Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
    });
    if spec.forbid_inter_turn_delay_cap && inter_turn_delay_cap.is_some_and(|cap| !cap.is_null()) {
        lock_violation!(
            "dataset.inter_turn_delay_cap_seconds",
            "scenario {scenario_name:?} preserves original inter-turn timing and forbids a per-turn delay cap (--inter-turn-delay-cap-seconds); remove the cap or set unsafe_override=true (--unsafe-override) for a non-comparable run with submission_valid=false"
        );
    }
    let cache_bust_target = dataset
        .and_then(|dataset| match dataset {
            Dataset::Synthetic(dataset) => dataset
                .prompts
                .cache_bust
                .map(|cache_bust| cache_bust.target),
            Dataset::File(dataset) => dataset.cache_bust.map(|cache_bust| cache_bust.target),
            Dataset::Public(dataset) => dataset.cache_bust.map(|cache_bust| cache_bust.target),
            Dataset::AgentTasks(_) => None,
        })
        .unwrap_or_default();
    let cache_bust_target = dataset
        .and_then(synthesis_cache_bust_target)
        .unwrap_or(cache_bust_target);
    let required_cache_bust = spec.require_cache_bust.map(|target| match target {
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::None => CacheBustTarget::None,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix => {
            CacheBustTarget::SystemPrefix
        }
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemSuffix => {
            CacheBustTarget::SystemSuffix
        }
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix => {
            CacheBustTarget::FirstTurnPrefix
        }
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix => {
            CacheBustTarget::FirstTurnSuffix
        }
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::WarmupIsolationSystem => {
            CacheBustTarget::WarmupIsolationSystem
        }
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::WarmupIsolationFirstTurn => {
            CacheBustTarget::WarmupIsolationFirstTurn
        }
    });
    if spec.timing_mode.eq_ignore_ascii_case("agentic_replay")
        && matches!(
            cache_bust_target,
            CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
        )
    {
        lock_violation!(
            "dataset.cache_bust",
            "warmup-isolation cache-bust is incompatible with the agentic_replay workload: \
             the [warmup] marker mutates Turn objects that persist from warmup into profiling. \
             Use cache_bust=none for agentic_replay workloads or one of the RID-based targets \
             (system_prefix, first_turn_prefix, etc.) for per-trajectory isolation, or set \
             unsafe_override=true (--unsafe-override) for a non-comparable run with \
             submission_valid=false"
        );
    }
    if required_cache_bust.is_some_and(|required| required != cache_bust_target) {
        lock_violation!(
            "dataset.cache_bust",
            "scenario {scenario_name:?} requires its configured cache_bust target"
        );
    }

    // Oracle parity: the canonical-name match is exact and
    // case-sensitive, so a case-variant name with no kind is not a profiling
    // phase here — matching the scenario timing-mode defaulters, which stamp
    // nothing on it. Such a phase that would still execute as profiling was
    // refused above, so every phase that executes as profiling is held to
    // these locks.
    let profiling_phases = cfg.phases.as_deref().into_iter().flatten().filter(|phase| {
        matches!(
            infer_phase_role(&phase.common.name, phase.common.kind),
            Some(PhaseRole::Profiling)
        )
    });
    for phase in profiling_phases {
        if !phase
            .common
            .timing_mode
            .as_deref()
            .is_some_and(|mode| mode.eq_ignore_ascii_case(&spec.timing_mode))
        {
            lock_violation!(
                "phases.timing_mode",
                "scenario {scenario_name:?} requires profiling timing_mode={}",
                spec.timing_mode
            );
        }
        let minimum_duration = spec.min_benchmark_duration_seconds as f64;
        if minimum_duration > 0.0 && phase.common.duration.unwrap_or_default() < minimum_duration {
            lock_violation!(
                "phases.duration",
                "scenario {scenario_name:?} requires profiling duration >= {minimum_duration}"
            );
        }
    }
    if !spec.require_loader.is_empty() {
        if !aiperf_workloads::agentx::scenario::loader_allowed(loader, &spec.require_loader) {
            lock_violation!(
                "dataset.format",
                "scenario {scenario_name:?} requires one of the configured scenario loaders"
            );
        }
        if let Some(violation) = agentx_mooncake_violation(&spec, loader) {
            lock_violation!(violation.flag.as_str(), "{violation}");
        }
        use aiperf_core::model::report::agentx_provenance::{
            AGENTX_WEKA_HF_REPO, is_agentx_scenario,
        };
        use aiperf_workloads::agentx::scenario::{WEKA_HF_LOADER, WEKA_TRACE_LOADER};
        if is_agentx_scenario(&spec.name) {
            if loader == Some(WEKA_TRACE_LOADER) {
                lock_violation!(
                    "dataset.source",
                    "scenario {:?} cannot verify corpus identity for a local weka_trace corpus; \
                     use a with-subagents --public-dataset alias or --public-dataset weka_hf \
                     --hf-weka-dataset {AGENTX_WEKA_HF_REPO}; for a non-comparable run explicitly \
                     set unsafe_override=true in protocol-v2 cfg (CLI: --unsafe-override), \
                     which stamps submission_valid=false",
                    spec.name
                );
            }
            if loader == Some(WEKA_HF_LOADER) {
                let source = dataset.and_then(|dataset| match dataset {
                    Dataset::Public(dataset) => Some(&dataset.source),
                    Dataset::Synthetic(_) | Dataset::File(_) | Dataset::AgentTasks(_) => None,
                });
                let is_pinned = source.is_some_and(|source| {
                    source.get("type").and_then(serde_json::Value::as_str) == Some("hugging_face")
                        && source.get("dataset").and_then(serde_json::Value::as_str)
                            == Some(AGENTX_WEKA_HF_REPO)
                });
                if !is_pinned {
                    lock_violation!(
                        "dataset.source",
                        "scenario {:?} only allows --public-dataset weka_hf with \
                         --hf-weka-dataset {AGENTX_WEKA_HF_REPO} (protocol-v2: public dataset \
                         source.type=hugging_face, source.dataset={AGENTX_WEKA_HF_REPO}); \
                         for a non-comparable run explicitly set unsafe_override=true in \
                         protocol-v2 cfg (CLI: --unsafe-override), which stamps submission_valid=false",
                        spec.name
                    );
                }
            }
            // Catalog aliases are admitted by name, but the legacy
            // load path fetches the AUTHORED source coordinates — so an
            // allowed alias carrying mismatched or empty coordinates would
            // run a different corpus under the pinned alias identity. The
            // alias's accepted source identity is the catalog's pinned
            // coordinates; require them exactly.
            if let Some(Dataset::Public(public)) = dataset
                && loader != Some(WEKA_HF_LOADER)
                && let Some((canonical, meta)) =
                    aiperf_core::config::model::public_catalog::lookup_entry(&public.name)
            {
                let pinned = meta.source.as_object();
                let authored = public.source.as_object();
                let matches = ["type", "dataset", "subset", "split", "revision"]
                    .iter()
                    .all(|key| {
                        authored.and_then(|a| a.get(*key)) == pinned.and_then(|p| p.get(*key))
                    });
                if !matches {
                    lock_violation!(
                        "dataset.source",
                        "scenario {:?} only allows --public-dataset {canonical} with its pinned \
                         catalog source ({}); for a non-comparable run explicitly set \
                         unsafe_override=true in protocol-v2 cfg (CLI: --unsafe-override), \
                         which stamps submission_valid=false",
                        spec.name,
                        meta.source
                    );
                }
            }
        }
    }
    if let Some(required) = spec.system_idle_gap_cap_seconds
        && cfg.system_idle_gap_cap_seconds != Some(required)
    {
        lock_violation!(
            "system_idle_gap_cap_seconds",
            "scenario {scenario_name:?} requires system_idle_gap_cap_seconds={required}"
        );
    }

    Ok(())
}

#[cfg(test)]
fn scenario_locks_satisfied(cfg: &aiperf_core::config::model::config::BenchmarkConfig) -> bool {
    check_effective_scenario_locks(cfg, false, None).is_ok()
}

/// Evaluate every generic scenario lock without the unsafe bypass, retaining its
/// actual stable field reasons. Call on the original run, before worker normalization.
pub(crate) fn effective_scenario_submission(
    cfg: &aiperf_core::config::model::config::BenchmarkConfig,
) -> Result<Option<aiperf_core::model::report::aggregate_output::ScenarioSubmission>> {
    let Some(scenario) = cfg.scenario.as_ref() else {
        return Ok(None);
    };
    let mut reasons = Vec::new();
    check_effective_scenario_locks(cfg, false, Some(&mut reasons))?;
    let mut submission = aiperf_core::model::report::aggregate_output::ScenarioSubmission {
        scenario: scenario.clone(),
        submission_valid: true,
        submission_invalid_reasons: Vec::new(),
    };
    if !reasons.is_empty() {
        submission.invalidate("unsafe_override");
        submission.invalidate("non_comparable");
        for reason in reasons {
            submission.invalidate(reason);
        }
    }
    Ok(Some(submission))
}

fn dataset_synthesis(
    dataset: &aiperf_core::config::model::dataset::Dataset,
) -> Option<&serde_json::Value> {
    match dataset {
        aiperf_core::config::model::dataset::Dataset::Synthetic(_) => None,
        aiperf_core::config::model::dataset::Dataset::File(dataset) => dataset.synthesis.as_ref(),
        aiperf_core::config::model::dataset::Dataset::Public(dataset) => dataset.synthesis.as_ref(),
        aiperf_core::config::model::dataset::Dataset::AgentTasks(_) => None,
    }
}

fn synthesis_cache_bust_target(
    dataset: &aiperf_core::config::model::dataset::Dataset,
) -> Option<aiperf_core::config::model::dataset::CacheBustTarget> {
    use aiperf_core::config::model::dataset::CacheBustTarget;

    match dataset_synthesis(dataset)
        .and_then(|synthesis| synthesis.get("cache_bust_target"))
        .and_then(serde_json::Value::as_str)
    {
        Some("none") => Some(CacheBustTarget::None),
        Some("system_prefix") => Some(CacheBustTarget::SystemPrefix),
        Some("system_suffix") => Some(CacheBustTarget::SystemSuffix),
        Some("first_turn_prefix") => Some(CacheBustTarget::FirstTurnPrefix),
        Some("first_turn_suffix") => Some(CacheBustTarget::FirstTurnSuffix),
        Some("warmup_isolation_system") => Some(CacheBustTarget::WarmupIsolationSystem),
        Some("warmup_isolation_first_turn") => Some(CacheBustTarget::WarmupIsolationFirstTurn),
        Some(_) | None => None,
    }
}

/// Exactly one typed response emitted for a protocol-v2 request.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum ResponseV2 {
    /// Response to a side-effect-free validation operation.
    Validation(RunValidationV2),
    /// Terminal response to an execution operation.
    Terminal(Box<RunTerminalV2>),
}

fn resolve_entropy_root() -> u64 {
    aiperf_core::rng::RngRoot::new(None).derive_seed_or_entropy("effective_run_root")
}

/// The result of materializing one validated workload's canonical prepared
/// input for portable cache creation.
#[derive(Debug)]
pub struct MaterializedPreparedInput {
    /// The source-independent, opaque runtime snapshot.
    pub snapshot: crate::phase::precache::RuntimePreparedInputSnapshot,
    /// Effective tokenizer identity used to produce the snapshot, when this
    /// workload has a tokenizer.
    pub tokenizer: Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>,
    /// The exact workload id this run selected, for archive provenance.
    pub workload_id: String,
    /// The exact transport id this run selected, for archive provenance.
    pub transport_id: String,
    /// Root used while producing the frozen snapshot; provenance only on restore.
    pub effective_random_seed: u64,
}

/// One coordinator result plus the process exit status that carries it.
#[derive(Debug)]
pub struct ProcessResultV2 {
    /// Exactly one response object for stdout JSONL.
    pub response: ResponseV2,
    /// Zero for success, one for a validated run failure, and 130 for a run a
    /// cancellation superseded or a directly cancelled engine
    /// (`cancellation_supersedes_outcome_failure`, `cancellation_failure`);
    /// the coordinator emits no other value. Protocol failures (unreadable
    /// envelope, unserializable response) never reach here and exit 2 from the
    /// `execute_mode` wrapper instead.
    pub exit_code: i32,
}

/// Frozen implementation universe for one fresh runner child.
///
/// A custom statically linked executable injects alternate registry factories
/// or graph-input adapters here. The execution coordinator and all hot-path
/// scheduling code remain unchanged.
pub struct Coordinator {
    distribution_id: DistributionIdentity,
    product_registry: Arc<AIPerfRegistry>,
    execution_factories: ExecutionFactories,
    graph_inputs: Arc<dyn GraphInputAdapterResolver>,
    dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
    sidecar_inputs: Arc<dyn SidecarInputAdapterResolver>,
}

impl std::fmt::Debug for Coordinator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Coordinator")
            .field("distribution_id", &self.distribution_id.get())
            .field("transports", &self.product_registry.transport_descriptors())
            .field("workloads", &self.product_registry.workload_descriptors())
            .finish_non_exhaustive()
    }
}

/// Refuse a restored linear dataset that carries a verbatim system prompt
/// alongside a turn dispatching an authored raw body.
///
/// The composing path refuses this combination, but a warm archive created
/// before that guard (or with a different config) must refuse too. This
/// deliberately diverges from the oracle's cache-hit
/// `all_turns_source_loaded_payloads` check, which is an `all`: on a mixed
/// archive (some payload turns, some structured turns) the oracle proceeds and
/// silently drops the prompt on the raw turns, while this content-based `any`
/// refuses the run. Refusing is the honest outcome. Only the linear plan can
/// carry raw bodies.
fn refuse_verbatim_system_prompt_on_restored_linear(
    run: &aiperf_core::config::model::BenchmarkRun,
    dataset: &crate::phase::execute::plan::NativeDatasetPlan,
) -> Result<()> {
    if !aiperf_workloads::planning::system_prompt_present(run) {
        return Ok(());
    }
    let crate::phase::execute::plan::NativeDatasetPlan::PreparedLinear(input) = dataset else {
        return Ok(());
    };
    if aiperf_workloads::dataset::runtime_dataset::any_turn_carries_raw_body(
        input.dataset.conversations(),
        input.dataset.segments().as_ref(),
    )? {
        bail!(
            "{}",
            aiperf_workloads::dataset::runtime_dataset::VERBATIM_SYSTEM_PROMPT_RAW_PAYLOAD_ERROR
        );
    }
    Ok(())
}

/// Every surface that reaches [`Coordinator::validate_run_static`].
///
/// This is the single source of truth for the "which commands run static
/// admission" enumeration. The per-check doc comments restate it for local
/// context, but this list is authoritative; a per-check copy drifts silently
/// when a new caller appears.
///
/// The `static_admission_inventory_matches_the_call_graph` test fails when a
/// production call site is added or removed without updating this list, when
/// the method's own doc stops naming a surface listed here, and when any doc
/// comment that enumerates the seam stops naming `config expand`.
pub const STATIC_ADMISSION_SURFACES: &[&str] = &[
    "config validate",
    "config expand",
    "profile",
    "controller",
    "worker-group",
    "Kubernetes",
];

/// Production call sites of [`Coordinator::validate_run_static`], as
/// `(repository-relative path, production call count)`.
///
/// Test modules are excluded: the count is of calls outside a top-level
/// `#[cfg(test)] mod … { … }` block, which is the only place this seam is
/// exercised in tests. Adding a caller means adding or bumping an entry here
/// and naming the surface it represents in [`STATIC_ADMISSION_SURFACES`].
#[cfg(any(test, feature = "test-util"))]
pub const STATIC_ADMISSION_CALL_SITES: &[(&str, usize)] = &[
    ("crates/aiperf/src/cache.rs", 2),
    ("crates/aiperf/src/config.rs", 1),
    ("crates/aiperf/src/execute_mode.rs", 2),
    ("crates/aiperf/src/kube/roles.rs", 1),
    ("crates/engine/src/distributed/worker_group.rs", 1),
    ("crates/engine/src/runtime/application.rs", 1),
];

impl Coordinator {
    /// Compose every startup registry exactly once for this child process.
    pub fn new(
        distribution_id: impl Into<DistributionIdentity>,
        product_registry_factory: &dyn AIPerfRegistryFactory,
        execution_factories: ExecutionFactories,
        graph_inputs: Arc<dyn GraphInputAdapterResolver>,
        dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
        sidecar_inputs: Arc<dyn SidecarInputAdapterResolver>,
    ) -> Result<Self> {
        let distribution_id = distribution_id.into();
        // An injected identity is validated here; a deferred one is validated
        // where it is stamped, so composition never has to hash the image.
        if let Some(value) = distribution_id.known_value() {
            validate_distribution_id(value)?;
        }
        // One registry of record: transports, workloads, endpoints, samplers, and
        // loaders all live in the single product registry composed here.
        let product_registry = product_registry_factory
            .build()
            .context("composing AIPerf product registry")?;
        product_registry
            .option_inventory()
            .context("validating registry option declarations")?;
        let product_registry = Arc::new(product_registry);
        Ok(Self {
            distribution_id,
            product_registry,
            execution_factories,
            graph_inputs,
            dataset_inputs,
            sidecar_inputs,
        })
    }

    /// Return the plugins.yaml-shaped catalog from this process's frozen registry.
    pub fn catalog(&self) -> Catalog {
        self.product_registry.catalog()
    }

    /// Return the identity of the complete executable image serving this process.
    pub fn distribution_id(&self) -> &str {
        self.distribution_id.get()
    }

    /// Validate resolved options against this exact frozen registry without preparation.
    pub fn validate_registry_options(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> std::result::Result<(), aiperf_core::registry::registry_option::RegistryDiagnostic> {
        use aiperf_core::registry::registry_option::RegistryOptionValidation as _;

        self.product_registry.validate_registry_options(run)
    }

    /// Builds a NativeGraph model-stage context from this application's frozen seams.
    ///
    /// NativeGraph model execution has no protocol-v2 sidecars. It still receives
    /// the exact registry, execution factories, and input resolvers that this
    /// coordinator composed at process startup.
    pub fn native_graph_context(
        &self,
        endpoint_profiles: Vec<
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2,
        >,
    ) -> Result<RunContext> {
        let sidecars = Arc::new(self.sidecar_inputs.prepare(&[])?);
        RunContext::new(
            self.distribution_id.clone(),
            self.product_registry.clone(),
            self.execution_factories.clone(),
            self.graph_inputs.clone(),
            self.dataset_inputs.clone(),
            sidecars,
            endpoint_profiles,
        )
    }

    /// Validate one canonical run against this process's frozen application
    /// without creating an artifact, binding a listener, or sending a control
    /// request. Omitted file formats are content-probed on a clone so
    /// format-scoped validation and workload selection see the format the
    /// engine will load; a source the local process cannot probe defers with
    /// the format left unset rather than failing here.
    ///
    /// The surfaces that reach this seam are `config validate`,
    /// `config expand`, `profile` (direct execution), the distributed
    /// controller, the worker-group role, and the Kubernetes role entry;
    /// [`STATIC_ADMISSION_SURFACES`] is the machine-checked copy of that list,
    /// and the per-check doc comments point here rather than restating it. The
    /// engine invokes this before it decides whether to promote a direct run to
    /// a distributed controller.
    /// Worker-group entry invokes it again after authenticated registration,
    /// with the identity that registration proved.  `handle` retains its own
    /// response-oriented validation so it can preserve the existing diagnostic
    /// envelope contract during execution.
    pub fn validate_run_static(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
        role: RunRole,
    ) -> Result<()> {
        role.validate(run)?;
        run.validate_run_outer()?;
        aiperf_core::config::validate::validate(&run.cfg)?;
        // The oracle types the accuracy ids as plugin enums, so an id no
        // registered plugin provides fails config load there. Resolve them
        // against the native registry at the same admission seam so
        // `config validate` and every execution role agree.
        crate::runtime::accuracy_selection::validate_accuracy_selection(&run.cfg)?;
        // Format-scoped config guards (the Weka replay-options guard, the
        // nested-timestamp-basis and max_context_length scope checks) bind
        // only an explicitly set format, while an omitted file format is a
        // supported authored state the engine content-detects at load.
        // Resolve omitted formats on a clone and re-validate the resolved
        // config so an externally produced untyped-Weka run cannot skip those
        // guards. Selection consumes the SAME resolution outcome:
        // re-probing would repeat whole-document reads for linear inputs and
        // could detect a deferred source behind the validation result.
        let mut format_resolved = bench_phase!("run_clone", run.clone());
        let format_resolution = bench_phase!("format_resolve", {
            resolve_dataset_formats_for_static_admission(
                &mut format_resolved,
                self.product_registry.dataset_formats(),
            )
        })?;
        bench_phase!(
            "finite_replay_resolution",
            aiperf_core::config::validate::validate_finite_replay_format_resolution(
                &format_resolved.cfg,
                matches!(format_resolution, DatasetFormatResolution::Deferred),
            )
        )?;
        bench_phase!(
            "config_validate_2",
            aiperf_core::config::validate::validate(&format_resolved.cfg)
        )?;
        bench_phase!(
            "scenario_locks",
            validate_effective_scenario_locks(&format_resolved.cfg)
        )?;
        let selection = bench_phase!("selection", {
            self.product_registry
                .validate_selection_format_resolved(&format_resolved, format_resolution)
        })?;
        let endpoint_profiles = bench_phase!(
            "endpoint_profiles",
            validate_endpoint_profiles_v2(run, self.product_registry.endpoints())
        )?;
        bench_phase!(
            "registry_options",
            self.validate_registry_options(&format_resolved)
        )?;
        let sidecars = bench_phase!("sidecars", sidecars_for_run(run))?;
        let sidecar_inputs = bench_phase!("sidecar_prepare", {
            Arc::new(self.sidecar_inputs.prepare(&sidecars.authored_inputs())?)
        });
        let context = bench_phase!("run_context", {
            RunContext::new(
                self.distribution_id.clone(),
                self.product_registry.clone(),
                self.execution_factories.clone(),
                self.graph_inputs.clone(),
                self.dataset_inputs.clone(),
                sidecar_inputs,
                endpoint_profiles,
            )
        })?;
        #[cfg(feature = "streaming")]
        bench_phase!(
            "dataset_streams",
            self.product_registry
                .validate_dataset_streams_for_run(run, &context, &selection)
        )?;
        bench_phase!(
            "workload_validate_run",
            self.product_registry
                .validate_run(run, &context, &selection)
        )?;
        bench_phase!("report_metadata", {
            // Validate the metadata components without resolving the executable
            // identity: static validation must not pay the image hash.
            context.validate_report_metadata_components(
                selection.transport_id().to_owned(),
                selection.workload_id().to_owned(),
            )
        })?;
        bench_phase!("export_for_run", export_for_run(run))?;
        Ok(())
    }

    /// Load the selected scheduled corpus and return the structural facts
    /// distributed controller admission reads from it.
    ///
    /// Callers must run [`Self::validate_run_static`] first. This intentionally
    /// opens the configured dataset, unlike static validation, because DAG-root
    /// membership and per-conversation turn counts are established only by
    /// composition.
    pub fn distributed_corpus_facts(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        aiperf_core::segment_store::program::body::configured_body_max_slices()?;
        let selection = self.product_registry.validate_selection_for_run(run)?;
        let endpoint_profiles =
            validate_endpoint_profiles_v2(run, self.product_registry.endpoints())?;
        let sidecars = sidecars_for_run(run)?;
        let sidecar_inputs = Arc::new(self.sidecar_inputs.prepare(&sidecars.authored_inputs())?);
        let context = RunContext::new(
            self.distribution_id.clone(),
            self.product_registry.clone(),
            self.execution_factories.clone(),
            self.graph_inputs.clone(),
            self.dataset_inputs.clone(),
            sidecar_inputs,
            endpoint_profiles,
        )?;
        self.product_registry
            .distributed_corpus_facts(run, &context, &selection)
    }

    /// Prepare the controller's admission and published corpus in one lowering.
    pub fn prepare_distributed_corpus(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<crate::runtime::registry::DistributedPreparedCorpus> {
        aiperf_core::segment_store::program::body::configured_body_max_slices()?;
        let selection = self.product_registry.validate_selection_for_run(run)?;
        let endpoint_profiles =
            validate_endpoint_profiles_v2(run, self.product_registry.endpoints())?;
        let sidecars = sidecars_for_run(run)?;
        let sidecar_inputs = Arc::new(self.sidecar_inputs.prepare(&sidecars.authored_inputs())?);
        let context = RunContext::new(
            self.distribution_id.clone(),
            self.product_registry.clone(),
            self.execution_factories.clone(),
            self.graph_inputs.clone(),
            self.dataset_inputs.clone(),
            sidecar_inputs,
            endpoint_profiles,
        )?;
        self.product_registry
            .prepare_distributed_corpus(run, &context, &selection)
    }

    /// Materialize one validated workload's canonical prepared input without
    /// opening execution transports, for portable prepared-input cache creation.
    ///
    /// Callers must run [`Self::validate_run_static`] first. This intentionally
    /// loads the configured dataset source exactly once, like
    /// [`Self::distributed_corpus_facts`], but never resolves a transport
    /// binding or performs readiness/inference I/O: the returned snapshot is
    /// source-independent and safe to persist for a later process.
    pub fn materialize_prepared_input(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<MaterializedPreparedInput> {
        aiperf_core::segment_store::program::body::configured_body_max_slices()?;
        // Keep the caller's authored nullable seed intact for archive identity.
        let authored_random_seed = run.random_seed;
        let mut effective_run = run.clone();
        let effective_random_seed = effective_run
            .random_seed
            .unwrap_or_else(resolve_entropy_root);
        effective_run.random_seed = Some(effective_random_seed);
        let run = &effective_run;
        let selection = self.product_registry.validate_selection_for_run(run)?;
        let workload_id = selection.workload_id().to_owned();
        let transport_id = selection.transport_id().to_owned();
        let endpoint_profiles =
            validate_endpoint_profiles_v2(run, self.product_registry.endpoints())?;
        let sidecars = sidecars_for_run(run)?;
        let sidecar_inputs = Arc::new(self.sidecar_inputs.prepare(&sidecars.authored_inputs())?);
        let context = RunContext::new(
            self.distribution_id.clone(),
            self.product_registry.clone(),
            self.execution_factories.clone(),
            self.graph_inputs.clone(),
            self.dataset_inputs.clone(),
            sidecar_inputs,
            endpoint_profiles,
        )?
        .with_authored_random_seed(authored_random_seed);
        let materialized = self
            .product_registry
            .materialize_prepared_input_with_context(run, &context, selection)?;
        Ok(MaterializedPreparedInput {
            snapshot: materialized.snapshot,
            tokenizer: materialized.tokenizer,
            workload_id,
            transport_id,
            effective_random_seed,
        })
    }

    /// Resolve only the effective tokenizer identity for prepared-artifact
    /// compatibility validation, without loading the dataset source.
    pub fn tokenizer_for_run(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>> {
        let selection = self.product_registry.validate_selection_for_run(run)?;
        let endpoint_profiles =
            validate_endpoint_profiles_v2(run, self.product_registry.endpoints())?;
        let sidecars = sidecars_for_run(run)?;
        let sidecar_inputs = Arc::new(self.sidecar_inputs.prepare(&sidecars.authored_inputs())?);
        let context = RunContext::new(
            self.distribution_id.clone(),
            self.product_registry.clone(),
            self.execution_factories.clone(),
            self.graph_inputs.clone(),
            self.dataset_inputs.clone(),
            sidecar_inputs,
            endpoint_profiles,
        )?;
        self.product_registry
            .tokenizer_for_run(run, &context, &selection)
    }

    /// Validate or execute one strict authored envelope through the frozen registries.
    pub fn handle(&self, envelope: EnvelopeV2, sequencer: &Sequencer) -> ProcessResultV2 {
        self.handle_with_cancellation(envelope, None, None, sequencer)
    }

    /// Validate or execute one strict authored envelope with an optional
    /// runtime-only cooperative cancellation source and optional duplex
    /// live-publisher identity.
    pub fn handle_with_cancellation(
        &self,
        envelope: EnvelopeV2,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
        sequencer: &Sequencer,
    ) -> ProcessResultV2 {
        self.handle_with_source_overrides_and_cancellation(
            envelope,
            PreparedSourceOverrides::default(),
            cancellation,
            live_publisher,
            sequencer,
        )
    }

    /// Execute a canonical run with worker-local source and cancellation state
    /// kept outside its serializable/reportable request model.
    ///
    /// `sequencer` is the one per-process [`Sequencer`] shared by every
    /// terminal envelope this run can emit, so `RunTerminalV2::sequence`
    /// stays monotonic across every event this process writes. `live_publisher`
    /// is the analogous optional duplex-session identity a direct
    /// `--execute-v2` session's caller already owns; see
    /// [`crate::capture::execute::live_publisher::LivePublisherInputs`].
    pub fn handle_with_source_overrides_and_cancellation(
        &self,
        envelope: EnvelopeV2,
        source_overrides: PreparedSourceOverrides,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
        sequencer: &Sequencer,
    ) -> ProcessResultV2 {
        self.handle_impl(
            envelope,
            source_overrides,
            cancellation,
            live_publisher,
            sequencer,
            None,
        )
    }

    /// Execute a canonical run whose dataset is restored from a portable
    /// prepared-input archive instead of loaded from `run.cfg.datasets`.
    ///
    /// This is the live-profile counterpart of [`Self::materialize_prepared_input`]:
    /// the archive was produced by a prior, distinct `aiperf cache create`
    /// process. The selected workload's ordinary source loader is never
    /// invoked. Ordinary scheduled remote sources are independently resolved
    /// for evidence comparison; prepared content is still taken exclusively
    /// from the archive. `archive_path` is read once, validated for
    /// integrity and provenance compatibility, and never reopened.
    /// `source_overrides` carries the same runtime-only state as every other
    /// execution path, including independently restored credential provenance.
    pub fn handle_with_restored_dataset(
        &self,
        envelope: EnvelopeV2,
        archive_path: &std::path::Path,
        source_overrides: PreparedSourceOverrides,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
        sequencer: &Sequencer,
    ) -> ProcessResultV2 {
        self.handle_impl(
            envelope,
            source_overrides,
            cancellation,
            live_publisher,
            sequencer,
            Some(archive_path),
        )
    }

    /// Resolve one prepared runner operation, either through the selected
    /// workload's ordinary source loader or, when `restored_dataset_archive`
    /// is set, from a validated portable prepared-input archive.
    fn prepare_selected_operation(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
        context: &RunContext,
        selection: crate::runtime::registry::ValidatedRunnerSelection,
        restored_dataset_archive: Option<&aiperf_workloads::precache::PreparedInputArchive>,
        tokenizer: Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>,
    ) -> Result<Box<dyn crate::runtime::registry::PreparedRunnerOperation>> {
        let Some(archive) = restored_dataset_archive else {
            return self
                .product_registry
                .prepare_with_context(run, context, selection);
        };
        let payload = archive
            .file(crate::phase::precache::ARCHIVE_DATASET_SNAPSHOT_MEMBER)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "prepared-input archive is missing its dataset snapshot member {:?}",
                    crate::phase::precache::ARCHIVE_DATASET_SNAPSHOT_MEMBER
                )
            })?;
        let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::decode(payload)
            .context("decode restored dataset snapshot")?;
        #[cfg(feature = "streaming")]
        if snapshot.kind() == aiperf_workloads::plan::CanonicalWorkloadKind::ShadowReplay {
            let stream_id = &run
                .cfg
                .shadow_replay
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("streaming archive requires shadow_replay"))?
                .stream;
            let restored = snapshot
                .restore_streaming(stream_id)
                .context("restore sealed streaming input")?;
            return self.product_registry.prepare_with_restored_streaming(
                run,
                context,
                selection,
                Arc::new(restored),
            );
        }
        let mut dataset = snapshot
            .restore(Arc::new(
                crate::phase::precache::UnreachableStaticAccuracyEvaluatorFactory,
            ))
            .context("restore dataset from prepared-input archive")?;
        let restored_provenance = match &dataset {
            crate::phase::execute::plan::NativeDatasetPlan::PreparedLinear(input) => {
                input.remote_provenance.as_ref()
            }
            crate::phase::execute::plan::NativeDatasetPlan::Graph(input) => {
                input.remote_provenance.as_ref()
            }
            _ => None,
        };
        crate::phase::precache::check_restored_remote_pin(run, restored_provenance)?;
        crate::phase::precache::check_archive_remote_acquisition(
            run,
            restored_provenance,
            context,
        )?;
        // Prepared content remains archive-bound. Future runtime choices use
        // this execution's resolved root, including older seedless archives.
        match &mut dataset {
            crate::phase::execute::plan::NativeDatasetPlan::PreparedLinear(input) => {
                input.random_seed = run.random_seed
            }
            crate::phase::execute::plan::NativeDatasetPlan::Graph(input) => {
                input.random_seed = run.random_seed
            }
            _ => {}
        }
        // A verbatim system prompt never reaches a raw authored body: that body
        // is dispatched byte-for-byte and bypasses endpoint formatting. The
        // composing path refuses the combination, but a warm archive created
        // before that guard (or with a different config) must refuse too. Only
        // the linear plan can carry raw bodies.
        refuse_verbatim_system_prompt_on_restored_linear(run, &dataset)?;
        self.product_registry
            .prepare_with_restored_dataset(run, context, selection, tokenizer, dataset)
    }

    fn handle_impl(
        &self,
        envelope: EnvelopeV2,
        source_overrides: PreparedSourceOverrides,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
        sequencer: &Sequencer,
        restored_dataset_archive: Option<&std::path::Path>,
    ) -> ProcessResultV2 {
        let operation = envelope.operation;
        let benchmark_id = Some(envelope.run.benchmark_id.clone());
        if cancellation
            .as_ref()
            .is_some_and(|cancellation| cancellation.is_cancelled())
        {
            return cancellation_failure(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                sequencer,
            );
        }
        if let Err(error) = envelope.validate_outer() {
            let message = format!("{error:#}");
            let path = message
                .strip_prefix("run.cfg.workload")
                .map(|_| "run.cfg.workload")
                .or_else(|| {
                    message
                        .strip_prefix("run.cfg.accuracy")
                        .map(|_| "run.cfg.accuracy")
                });
            return failure_with_path(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Validation,
                "invalid_run",
                message,
                path,
                1,
                sequencer,
            );
        }
        let mut run = envelope.run;
        // Library callers can enter protocol v2 without CLI dispatch. Keep the
        // engine-owned typed run, downstream validation, and exported input
        // config aligned with the endpoint's effective streaming policy.
        aiperf_core::endpoints::profile_validation::normalize_streaming(
            &mut run,
            self.product_registry.endpoints(),
        );
        if let Err(error) = aiperf_core::config::validate::validate(&run.cfg) {
            return failure(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Validation,
                "invalid_run",
                format!("{error:#}"),
                1,
                sequencer,
            );
        }

        let selection = match self.product_registry.validate_selection_for_run(&run) {
            Ok(selection) => selection,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_transport_workload_selection",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };

        let mut endpoint_profiles =
            match validate_endpoint_profiles_v2(&run, self.product_registry.endpoints()) {
                Ok(profiles) => profiles,
                Err(error) => {
                    return failure(
                        operation,
                        self.distribution_id().to_owned(),
                        benchmark_id,
                        FailureStageV2::Validation,
                        "invalid_endpoint_profiles",
                        format!("{error:#}"),
                        1,
                        sequencer,
                    );
                }
            };
        // Independently restored credential provenance joins every validated
        // endpoint config once, here at preparation: each worker-local binding
        // then redacts exact restored values (benign-named headers, URL
        // components, body extras) without heuristic name recollection.
        merge_restored_secret_provenance(&mut endpoint_profiles, source_overrides.secret_values());
        let sidecars = match sidecars_for_run(&run) {
            Ok(sidecars) => sidecars,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_sidecars",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        let sidecar_inputs = match self.sidecar_inputs.prepare(&sidecars.authored_inputs()) {
            Ok(sidecars) => Arc::new(sidecars),
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_sidecars",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        // The export's config copies are redacted against the actual restored
        // inventory, not header names; clone it before the overrides move into
        // the run context.
        let export_secret_values = source_overrides.secret_values().clone();
        let context = match RunContext::new(
            self.distribution_id.clone(),
            self.product_registry.clone(),
            self.execution_factories.clone(),
            self.graph_inputs.clone(),
            self.dataset_inputs.clone(),
            sidecar_inputs,
            endpoint_profiles,
        )
        .map(|context| {
            let context = context.with_source_overrides(source_overrides);
            let context = if let Some(cancellation) = cancellation.clone() {
                context.with_cancellation(cancellation)
            } else {
                context
            };
            if let Some(live_publisher) = live_publisher.clone() {
                context.with_live_publisher(live_publisher)
            } else {
                context
            }
        }) {
            Ok(context) => context,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_run_context",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        // Record what the user authored before the effective root is resolved
        // onto `run.random_seed` below: the plan's exported config copies echo
        // only an authored seed, and preparation only ever sees the normalized
        // run.
        let context = context.with_authored_random_seed(run.random_seed);
        // The stream resource is admitted before every preparation seam: no
        // source is opened, no factory prepares, no clock is read, and no lease
        // is taken until this returns. A refusal here is therefore free of
        // observable effects at the source or the endpoint. The prepared plan is
        // dropped: nothing consumes it here, and retaining a value nothing reads
        // would be dead state.
        #[cfg(feature = "streaming")]
        if let Err(error) = self
            .product_registry
            .validate_dataset_streams_for_run(&run, &context, &selection)
        {
            return failure_with_path(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Validation,
                "invalid_dataset_streams",
                format!("{error:#}"),
                Some("run.resources.dataset_streams"),
                1,
                sequencer,
            );
        }
        if let Err(error) = self
            .product_registry
            .validate_run(&run, &context, &selection)
        {
            return failure(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Validation,
                "invalid_transport_workload_run",
                format!("{error:#}"),
                1,
                sequencer,
            );
        }
        let transport_id = selection.transport_id().to_owned();
        let workload_id = selection.workload_id().to_owned();
        let mut report_run_metadata = match context.report_run_metadata(
            self.distribution_id.clone(),
            transport_id.clone(),
            workload_id.clone(),
        ) {
            Ok(run_metadata) => run_metadata,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_report_metadata",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };

        if operation == OperationV2::Validate {
            return ProcessResultV2 {
                response: ResponseV2::Validation(RunValidationV2 {
                    protocol_version: PROTOCOL_V2,
                    event: "run_validation",
                    benchmark_id,
                    success: true,
                    completeness: ValidationCompletenessV2::Static,
                    deferred_checks: vec![DeferredCheckV2 {
                        code: "workload_preparation".to_owned(),
                        path: "run.cfg".to_owned(),
                        reason: "dataset, tokenizer, endpoint-profile references, and transport resources require execution preparation"
                            .to_owned(),
                    }],
                    errors: Vec::new(),
                }),
                exit_code: 0,
            };
        }

        if cancellation
            .as_ref()
            .is_some_and(|cancellation| cancellation.is_cancelled())
        {
            return cancellation_failure(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                sequencer,
            );
        }
        if let Err(error) = aiperf_core::segment_store::program::body::configured_body_max_slices()
        {
            return terminal_failure(
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Preparation,
                "preparation_failed",
                format!("{error:#}"),
                1,
                sequencer,
            );
        }
        // Resolve operator-authored aliases and retain the canonical inode before
        // preparation or benchmark work; both readiness outcomes use this handle.
        let results_root = match aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(
            &run.artifact_dir,
        ) {
            Ok(root) => root,
            Err(error) => {
                return terminal_failure(
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Preparation,
                    "preparation_failed",
                    format!("results artifact root preflight failed: {error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        let results_root = Arc::new(results_root);
        run.artifact_dir = results_root.path().to_path_buf();
        let context = context.with_results_root(results_root.clone());
        // Authenticate archive compatibility against the AUTHORED nullable
        // seed before normalization. Retain the validated bytes; never reopen.
        let mut archive_tokenizer = None;
        let archived_input =
            match (|| -> Result<Option<aiperf_workloads::precache::PreparedInputArchive>> {
                let Some(path) = restored_dataset_archive else {
                    return Ok(None);
                };
                let archive = aiperf_workloads::precache::PrecacheArchive::read(path)
                    .with_context(|| {
                        format!("validate prepared-input archive {}", path.display())
                    })?;
                crate::phase::precache::check_archive_provenance_schema_version(
                    archive.config_provenance(),
                )?;
                let tokenizer = self
                    .product_registry
                    .tokenizer_for_run(&run, &context, &selection)?;
                crate::phase::precache::check_archive_provenance_compatible(
                    archive.config_provenance(),
                    &run,
                    &workload_id,
                    &transport_id,
                    tokenizer.as_ref(),
                )?;
                archive_tokenizer = tokenizer;
                crate::phase::precache::archive_effective_random_seed(archive.config_provenance())?;
                Ok(Some(archive))
            })() {
                Ok(archive) => archive,
                Err(error) => {
                    return terminal_failure(
                        self.distribution_id().to_owned(),
                        benchmark_id,
                        FailureStageV2::Preparation,
                        "preparation_failed",
                        format!("{error:#}"),
                        1,
                        sequencer,
                    );
                }
            };
        let authored_seed = run.random_seed;
        let archive_seed = archived_input.as_ref().and_then(|archive| {
            archive
                .config_provenance()
                .get("effective_random_seed")
                .and_then(serde_json::Value::as_u64)
        });
        let effective_seed = authored_seed
            .or(archive_seed)
            .unwrap_or_else(resolve_entropy_root);
        run.random_seed = Some(effective_seed);
        let replay_scope = if archived_input.is_some() {
            ReportSeedReplayScope::PreparedInputArchive
        } else {
            ReportSeedReplayScope::FreshMaterialization
        };
        report_run_metadata.random_seed = Some(effective_seed);
        report_run_metadata.random_seed_replay_scope = Some(replay_scope);
        if authored_seed.is_none() {
            tracing::debug!(random_seed = effective_seed, replay_scope = ?replay_scope,
                "Resolved effective random seed without an authored seed");
        }
        // The report name is derived from the authored export stem, and the
        // report is the run's committed authority. Guard the join: a bare
        // `Path::join` would let a Windows drive/volume prefix in the stem
        // replace the artifact directory and write outside it.
        let report_path = match aiperf_core::config::model::artifacts::report_artifact_path(
            &run.artifact_dir,
            run.cfg.artifacts.as_ref(),
        ) {
            Ok(path) => path,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_export",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        let mut export = match export_for_run_with_authored_seed(&run, authored_seed) {
            Ok(export) => export,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_export",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        let scope = serde_json::json!(replay_scope);
        if let Some(info) = export
            .genai_perf
            .envelope
            .run_info
            .as_mut()
            .and_then(serde_json::Value::as_object_mut)
        {
            info.insert("random_seed_replay_scope".into(), scope.clone());
        }
        if let Some(config) = export
            .genai_perf
            .envelope
            .input_config
            .as_mut()
            .and_then(|config| config.view_mut().as_object_mut())
        {
            config.insert("random_seed_replay_scope".into(), scope.clone());
        }
        for config in [
            &mut export.timeslice.input_config,
            &mut export.server_metrics.input_config,
        ] {
            if let Some(config) = config.view_mut().as_object_mut() {
                config.insert("random_seed_replay_scope".into(), scope.clone());
            }
        }
        // Inventory pass: name-based redaction cannot see a benign-named header
        // or variable carrying an environment-sourced secret, so redact the
        // exact known values across every exported config copy.
        export.redact_secret_values(&export_secret_values);
        if let Err(error) =
            aiperf_results::export::run_export::validate_selected_summary_export(&export)
        {
            return failure(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Validation,
                "invalid_selected_summary",
                format!("selected summary final input_config preflight failed: {error:#}"),
                1,
                sequencer,
            );
        }
        let export_dir = export_artifact_dir(&run.artifact_dir);
        if export.accuracy_jsonl.enabled
            && let Err(error) =
                aiperf_results::export::accuracy_jsonl::AccuracyJsonlExporter::begin_run(
                    &export_dir,
                    export.accuracy_jsonl.stem.as_deref(),
                )
        {
            return terminal_failure(
                self.distribution_id().to_owned(),
                benchmark_id,
                FailureStageV2::Preparation,
                "accuracy_export_initialization_failed",
                format!("{error:#}"),
                1,
                sequencer,
            );
        }
        let context = if operation == OperationV2::Execute
            && aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_none()
        {
            context.with_configuration_narrative()
        } else {
            context
        };
        let prepared_operation = match self.prepare_selected_operation(
            &run,
            &context,
            selection,
            archived_input.as_ref(),
            archive_tokenizer,
        ) {
            Ok(operation) => operation,
            Err(error) => {
                // Finalization failures must not wrap cancellation: they outrank it.
                if error.chain().any(|cause| {
                    cause.is::<aiperf_core::clock::cancellation::RunCancellationError>()
                }) {
                    return cancellation_failure(
                        operation,
                        self.distribution_id().to_owned(),
                        benchmark_id,
                        sequencer,
                    );
                }
                return terminal_failure(
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Preparation,
                    "preparation_failed",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        if let Some(metadata) = prepared_operation.dataset_metadata() {
            export
                .genai_perf
                .envelope
                .metadata
                .insert("dataset".to_owned(), serde_json::Value::Object(metadata));
        }
        if cancellation
            .as_ref()
            .is_some_and(|cancellation| cancellation.is_cancelled())
        {
            return cancellation_failure(
                operation,
                self.distribution_id().to_owned(),
                benchmark_id,
                sequencer,
            );
        }
        // Workloads without a tokenizer-preparation boundary begin their
        // native runtime-resource configuration here instead.
        context.announce_configuration();
        let recorded_replay_provenance = prepared_operation.recorded_replay_provenance().cloned();
        let scenario_submission = match effective_scenario_submission(&run.cfg) {
            Ok(submission) => submission,
            Err(error) => {
                return failure(
                    operation,
                    self.distribution_id().to_owned(),
                    benchmark_id,
                    FailureStageV2::Validation,
                    "invalid_run",
                    format!("{error:#}"),
                    1,
                    sequencer,
                );
            }
        };
        let mut transaction = CoordinatorReportTransaction {
            cancellation: cancellation.clone(),
            report_run_metadata,
            report_path: &report_path,
            export_dir: &export_dir,
            export: &mut export,
            exporters: self.product_registry.exporters(),
            agentx_fast: run.cfg.agentx_fast,
            // The report inventory matches what per-record redaction applies:
            // each prepared endpoint profile's configured secrets (API key,
            // sensitive header values, merged restored values) plus the
            // restored source overrides.
            report_secret_values: context
                .endpoint_profiles()
                .fold(export_secret_values, |secrets, (_, profile)| {
                    secrets.union(&profile.config.secret_values())
                }),
            scenario_submission,
            recorded_replay_provenance,
            defer_request_outcome: {
                #[cfg(feature = "distributed")]
                {
                    aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_some_and(
                        |partition| {
                            aiperf_core::model::distributed::WorkerGroupPartition::worker_group_count(
                                &partition,
                            ) > 1
                        },
                    )
                }
                #[cfg(not(feature = "distributed"))]
                {
                    false
                }
            },
        };
        match prepared_operation.execute(&mut transaction) {
            Ok(mut receipt) => {
                if let (Some(publisher), Some(mut summary)) =
                    (live_publisher.as_ref(), receipt.console_summary.take())
                {
                    summary.announce(crate::capture::execute::console_summary::record_lane_files(
                        run.cfg.artifacts.as_ref(),
                    ));
                    crate::capture::execute::console_summary::publish_console_summary(
                        publisher,
                        benchmark_id.as_deref().unwrap_or_default(),
                        summary,
                    );
                }
                if let Some(failure) = receipt.deferred_execution_failure.take() {
                    receipt
                        .run_metadata
                        .insert("transport".into(), transport_id);
                    receipt.run_metadata.insert("workload".into(), workload_id);
                    return partial_execution_failure_terminal(
                        receipt,
                        failure,
                        &report_path,
                        benchmark_id,
                        sequencer,
                    );
                }
                receipt
                    .run_metadata
                    .insert("transport".into(), transport_id);
                receipt.run_metadata.insert("workload".into(), workload_id);
                if cancellation_supersedes_outcome_failure(
                    receipt.was_cancelled,
                    receipt.profile_metric_coverage_failed.is_some(),
                    receipt.run_outcome_failure.as_ref(),
                ) {
                    return cancelled_receipt_terminal(
                        receipt,
                        &results_root,
                        report_path,
                        benchmark_id,
                        sequencer,
                    );
                }
                if !receipt.failed_exporters.is_empty() {
                    if let Err(error) = commit_receipt_partial_marker(&results_root, &receipt) {
                        let failed_exporters = &receipt.failed_exporters;
                        return terminal_failure_after_report(
                            benchmark_id,
                            &report_path,
                            "results_ready_marker_failed",
                            format!(
                                "primary exporter(s) failed ({}) and partial results marker \
                                 publication failed: {error:#}",
                                failed_exporters.join(", ")
                            ),
                            receipt.run_metadata,
                            sequencer,
                        );
                    }
                    return terminal_failure_after_report(
                        benchmark_id,
                        &report_path,
                        "export_failed",
                        format!(
                            "primary exporter(s) failed: {}",
                            receipt.failed_exporters.join(", ")
                        ),
                        receipt.run_metadata,
                        sequencer,
                    );
                }
                let summary_observation = receipt.summary_observation;
                let run_metadata = receipt.run_metadata;
                // Request-outcome and coverage verdicts do not retract the
                // committed native report. An all-failed run retains that report
                // while suppressing oracle result readiness; export/artifact
                // failures and the explicit cancelled-no-records case also
                // withhold readiness. These verdicts return before the ordinary
                // success publisher below, so only they may publish early.
                #[cfg(feature = "distributed")]
                let is_distributed_worker =
                    aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env()
                        .is_some();
                #[cfg(not(feature = "distributed"))]
                let is_distributed_worker = false;
                let complete_failure_error = if receipt.was_cancelled {
                    None
                } else {
                    receipt
                        .run_outcome_failure
                        .as_ref()
                        .map(|failure| failure.message().to_owned())
                        .or_else(|| {
                            receipt
                                .profile_metric_coverage_failed
                                .as_ref()
                                .map(|failures| failures.join("; "))
                        })
                };
                if !receipt.server_metrics_collection_stopped
                    && (receipt.run_outcome_failure.is_some()
                        || receipt.profile_metric_coverage_failed.is_some())
                    && let Err(error) = commit_complete_results_marker(
                        &results_root,
                        if receipt.was_cancelled {
                            RunOutcomeV2::Cancelled
                        } else {
                            RunOutcomeV2::Failed
                        },
                        complete_failure_error.as_deref(),
                        receipt.run_outcome_failure.as_ref(),
                        is_distributed_worker,
                    )
                {
                    return terminal_failure_after_report(
                        benchmark_id,
                        &report_path,
                        "results_ready_marker_failed",
                        format!("complete results marker publication failed: {error:#}"),
                        run_metadata,
                        sequencer,
                    );
                }
                if let Some(terminal) = publish_stopped_partial_before_coverage(
                    receipt.server_metrics_collection_stopped,
                    receipt.run_outcome_failure.as_ref(),
                    receipt.profile_metric_coverage_failed.as_deref(),
                    &results_root,
                    is_distributed_worker,
                    PartialReadyTerminal {
                        summary_observation: summary_observation.clone(),
                        run_metadata: run_metadata.clone(),
                        benchmark_id: benchmark_id.clone(),
                        report_path: &report_path,
                    },
                    sequencer,
                ) {
                    return terminal;
                }
                if let Some(outcome_failure) = receipt.run_outcome_failure {
                    return ProcessResultV2 {
                        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
                            protocol_version: PROTOCOL_V2,
                            event: RunEventKindV2::RunTerminal,
                            sequence: sequencer.next(),
                            benchmark_id,
                            outcome: RunOutcomeV2::Failed,
                            success: false,
                            report_path: Some(report_path),
                            summary_observation: Some(summary_observation),
                            stage: Some(FailureStageV2::Execution),
                            // Core sanitizes each untrusted cause before
                            // composing trusted counts and the report pointer.
                            errors: vec![DiagnosticV2 {
                                code: outcome_failure.code.to_owned(),
                                message: outcome_failure.message().to_owned(),
                                path: None,
                            }],
                            diagnostic_artifacts: Vec::new(),
                            run_metadata,
                        })),
                        exit_code: 1,
                    };
                }
                if let Some(failures) = receipt.profile_metric_coverage_failed {
                    return ProcessResultV2 {
                        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
                            protocol_version: PROTOCOL_V2,
                            event: RunEventKindV2::RunTerminal,
                            sequence: sequencer.next(),
                            benchmark_id,
                            outcome: RunOutcomeV2::Failed,
                            success: false,
                            report_path: Some(report_path),
                            summary_observation: Some(summary_observation),
                            stage: Some(FailureStageV2::Execution),
                            errors: failures
                                .into_iter()
                                .map(|message| {
                                    diagnostic(
                                        aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE,
                                        message,
                                    )
                                })
                                .collect(),
                            diagnostic_artifacts: Vec::new(),
                            run_metadata,
                        })),
                        exit_code: 1,
                    };
                }
                // Worker artifacts are not a complete distributed result set;
                // the controller is the sole distributed readiness owner, even
                // when only one worker group participates. The oracle appends
                // `SERVER_METRICS_COLLECTION_STOPPED` to its
                // run exit errors, so a run whose retained-history budget
                // tripped exits non-zero even though inference and export
                // completed and the report is authoritative.
                // A distributed worker ships its degraded partition with a
                // successful transport terminal. The controller merges every
                // worker's canonical records before owning the run-level
                // telemetry failure and partial-readiness verdict; a worker
                // exit 1 here would make watcher teardown race that merge.
                let defer_to_direct_control_owner = live_publisher
                    .as_ref()
                    .is_some_and(|publisher| publisher.defer_complete_readiness_to_caller);
                if defer_to_direct_control_owner {
                    let handoff =
                        crate::capture::execute::live_publisher::CompleteReadinessHandoff {
                            results_root: results_root.clone(),
                            caller_owns: !is_distributed_worker,
                        };
                    if let Some(publisher) = live_publisher.as_ref()
                        && publisher.complete_readiness.set(handoff).is_err()
                    {
                        return terminal_failure_after_report(
                            benchmark_id,
                            &report_path,
                            "results_ready_marker_failed",
                            "complete results readiness handoff was already initialized".to_owned(),
                            run_metadata.clone(),
                            sequencer,
                        );
                    }
                }
                let readiness_diagnostic = if is_distributed_worker || defer_to_direct_control_owner
                {
                    None
                } else {
                    match results_root.commit_ready_marker(
                        aiperf_core::fsio::results_root::ResultsReadyAttestation {
                            outcome: RunOutcomeV2::Succeeded,
                            terminal_error: None,
                            failed_exporters: &[],
                        },
                    ) {
                        Ok(_) => None,
                        Err(error)
                            if error
                                .downcast_ref::<aiperf_core::fsio::results_root::ResultsArtifactDurabilityError>()
                                .is_some() =>
                        {
                            Some(diagnostic(
                                "results_ready_marker_degraded",
                                format!(
                                    "complete results marker was published as Succeeded, but \
                                     directory sync failed; retaining the successful terminal \
                                     with degraded readiness durability: {error:#}"
                                ),
                            ))
                        }
                        Err(error) => {
                            return terminal_failure_after_report(
                                benchmark_id,
                                &report_path,
                                "results_ready_marker_failed",
                                format!("complete results marker publication failed: {error:#}"),
                                run_metadata.clone(),
                                sequencer,
                            );
                        }
                    }
                };
                ProcessResultV2 {
                    response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
                        protocol_version: PROTOCOL_V2,
                        event: RunEventKindV2::RunTerminal,
                        sequence: sequencer.next(),
                        benchmark_id,
                        outcome: RunOutcomeV2::Succeeded,
                        success: true,
                        report_path: Some(report_path),
                        summary_observation: Some(summary_observation),
                        stage: None,
                        errors: readiness_diagnostic.into_iter().collect(),
                        diagnostic_artifacts: Vec::new(),
                        run_metadata,
                    })),
                    exit_code: 0,
                }
            }
            Err(error) => {
                // Finalization failures must not wrap cancellation: they outrank it.
                if error.chain().any(|cause| {
                    cause.is::<aiperf_core::clock::cancellation::RunCancellationError>()
                }) {
                    return cancellation_failure(
                        operation,
                        self.distribution_id().to_owned(),
                        benchmark_id,
                        sequencer,
                    );
                }
                if let Some(failure) = error.downcast_ref::<CommittedReportFailureMetadata>() {
                    terminal_failure_after_report(
                        benchmark_id,
                        &failure.report_path,
                        "reporting_failed",
                        failure.message.clone(),
                        committed_failure_run_metadata(&error),
                        sequencer,
                    )
                } else if let Some(failure) =
                    error.downcast_ref::<aiperf_results::report::io::report::ReportCommittedError>()
                {
                    terminal_failure_after_report(
                        benchmark_id,
                        &failure.report_path,
                        "reporting_failed",
                        failure.message.clone(),
                        committed_failure_run_metadata(&error),
                        sequencer,
                    )
                } else if let Some(failure) = error.downcast_ref::<PostCommitReportFailure>() {
                    terminal_failure_after_report(
                        benchmark_id,
                        &failure.report_path,
                        failure.code,
                        failure.message.clone(),
                        committed_failure_run_metadata(&error),
                        sequencer,
                    )
                } else if let Some(failure) = error.downcast_ref::<PreparedRunFailure>() {
                    terminal_failure_with_artifacts(
                        self.distribution_id().to_owned(),
                        benchmark_id,
                        failure.stage,
                        &failure.code,
                        failure.message.clone(),
                        failure.diagnostic_artifacts.clone(),
                        1,
                        sequencer,
                    )
                } else {
                    #[cfg(feature = "distributed")]
                    let code = if error.downcast_ref::<crate::distributed::worker_group::WorkerGroupTransferInterrupted>().is_some() {
                        "worker_interrupted"
                    } else { "execution_failed" };
                    #[cfg(not(feature = "distributed"))]
                    let code = "execution_failed";
                    terminal_failure(
                        self.distribution_id().to_owned(),
                        benchmark_id,
                        FailureStageV2::Execution,
                        code,
                        format!("{error:#}"),
                        1,
                        sequencer,
                    )
                }
            }
        }
    }

    /// Borrow the exact frozen product registry used by this process.
    pub fn product_registry(&self) -> &AIPerfRegistry {
        self.product_registry.as_ref()
    }

    /// Borrow the frozen execution factories selected for this application image.
    pub fn execution_factories(&self) -> &ExecutionFactories {
        &self.execution_factories
    }
}

/// Runtime facts needed by the results API when a committed-report operation
/// fails before a receipt can be returned.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
struct CommittedReportFailureMetadata {
    message: String,
    report_path: PathBuf,
    run_metadata: BTreeMap<String, String>,
}

/// A required lifecycle action failed after `aiperf-v2.json` became durable.
#[derive(Debug, thiserror::Error)]
#[error("{code}: {message}")]
struct PostCommitReportFailure {
    code: &'static str,
    message: String,
    report_path: PathBuf,
    run_metadata: BTreeMap<String, String>,
}

struct CoordinatorReportTransaction<'a> {
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    report_run_metadata: ReportRunMetadata,
    report_path: &'a Path,
    export_dir: &'a Path,
    export: &'a mut aiperf_core::model::report::export_config::ExportConfig,
    exporters: &'a aiperf_results::export::ExporterRegistry,
    agentx_fast: bool,
    scenario_submission: Option<aiperf_core::model::report::aggregate_output::ScenarioSubmission>,
    recorded_replay_provenance: Option<aiperf_workloads::plan::RecordedReplayProvenanceFacts>,
    defer_request_outcome: bool,
    report_secret_values: aiperf_core::model::exchange::redact::SecretValues,
}

impl PreparedRunTransaction for CoordinatorReportTransaction<'_> {
    fn commit_authoritative(
        &mut self,
        mut outcome: PreparedRunOutcome,
    ) -> Result<PreparedRunCommit> {
        if let Some(failure) = outcome.deferred_execution_failure.as_mut() {
            failure.sanitize();
            outcome.native_report.summary.incomplete_reason = Some(failure.message.clone());
        }
        // This snapshot is the cancellation boundary. Exporters and terminal
        // construction consume the same immutable report after this point.
        outcome.native_report.summary.was_cancelled |= self
            .cancellation
            .as_ref()
            .is_some_and(|source| source.is_cancelled());
        // A worker slice may have no successes, and cover only part of the
        // profiling duration, even when the complete run does. Keep
        // operational failures fatal; the controller owns the request-tally
        // and profile-metric coverage verdicts after all partitions are
        // durably merged.
        let run_outcome_failure =
            classify_request_outcome(&outcome.native_report, self.report_path)
                .filter(|failure| {
                    !self.defer_request_outcome
                        || !matches!(
                            failure.code,
                            "no_requests_completed"
                                | "all_requests_cancelled"
                                | "all_requests_failed"
                                | "all_requests_failed_or_cancelled"
                                | "profile_metric_coverage_validation_failed"
                        )
                })
                .or_else(|| {
                    // The plan-fidelity gate of a single-process run; a worker
                    // group defers it to the controller's merged tally.
                    outcome
                        .native_report
                        .summary
                        .plan_fidelity_violation
                        .as_deref()
                        .filter(|_| !self.defer_request_outcome)
                        .map(|message| {
                            aiperf_core::model::report::report_view::RequestOutcomeFailure::new(
                                aiperf_core::model::report::report_view::PLAN_FIDELITY_GATE_FAILED,
                                message,
                            )
                        })
                });
        // The AgentX coverage gate of a single-process run; a worker group
        // defers it to the controller's merged tally and phase lifecycle.
        let profile_metric_coverage_failed = if self.defer_request_outcome {
            None
        } else {
            crate::kernel::profile_metric_coverage::profile_metric_coverage_failures(
                &outcome.native_report.profile_metric_coverage,
            )
        };
        attach_submission_inputs(
            self.export,
            self.agentx_fast,
            self.scenario_submission.as_ref(),
            self.recorded_replay_provenance.as_ref(),
            outcome.recorded_replay_complete,
            &outcome.native_report.profile_metric_coverage,
        )?;
        if profile_metric_coverage_failed.is_some() {
            self.export
                .genai_perf
                .envelope
                .runtime_submission_invalid_reasons
                .push(
                    aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE
                        .to_owned(),
                );
        }
        if let Some(failure) = &run_outcome_failure
            && failure.code == "profile_metric_coverage_validation_failed"
        {
            let reasons = &mut self
                .export
                .genai_perf
                .envelope
                .runtime_submission_invalid_reasons;
            if !reasons.iter().any(|reason| reason == failure.code) {
                reasons.push(failure.code.to_owned());
            }
        }
        let PreparedRunOutcome {
            mut native_report,
            resolved_sessions,
            report_facts,
            recorded_replay_complete: _,
            run_metadata,
            report_commit,
            deferred_execution_failure,
        } = outcome;
        // The oracle records manager's profiling tally.
        let (valid, errors) =
            aiperf_core::model::report::report_view::request_record_counts(&native_report);
        aiperf_core::oracle_log!(RecordsProcessed { valid, errors });
        aiperf_core::oracle_log!(ProcessingRecordsResults);
        let mut failure_run_metadata = run_metadata.clone();
        crate::runtime::registry::record_summary_metadata(
            &native_report.summary,
            &mut failure_run_metadata,
        );
        // The restored inventory also covers endpoint URLs the report
        // persists, not only the exported config copies.
        native_report.redact_secret_values(&self.report_secret_values);
        let native_report = finalize_and_write_native_report_json(
            native_report,
            self.report_run_metadata.clone(),
            report_facts,
            self.report_path,
        )
        .map_err(|error| match error
            .downcast_ref::<aiperf_results::report::io::report::ReportCommittedError>(
        ) {
            Some(failure) => anyhow::Error::new(CommittedReportFailureMetadata {
                message: failure.message.clone(),
                report_path: failure.report_path.clone(),
                run_metadata: failure_run_metadata.clone(),
            }),
            None => error,
        })?;
        record_milestone("report_rename");
        // The internal authority artifact is diagnostics, not a user-facing
        // export: the user-facing names are logged by the exporters.
        tracing::debug!(report = %self.report_path.display(), "Report written");
        if let Some(report_commit) = report_commit {
            report_commit.commit().map_err(|error| {
                anyhow::Error::new(PostCommitReportFailure {
                    code: "report_commit_failed",
                    message: format!("post-persistence report lifecycle commit failed: {error:#}"),
                    report_path: self.report_path.to_path_buf(),
                    run_metadata: failure_run_metadata,
                })
            })?;
        }
        // The run log carries the classified error groups for every run,
        // mixed-success included: the all-failed guidance only
        // exists when nothing succeeded.
        aiperf_core::model::report::report_view::log_request_error_summary(
            "coordinator",
            &native_report.errors,
        );
        Ok(PreparedRunCommit {
            native_report,
            resolved_sessions,
            run_metadata,
            run_outcome_failure,
            deferred_execution_failure,
            profile_metric_coverage_failed,
        })
    }

    fn finish(&mut self, committed: PreparedRunCommit) -> Result<PreparedRunReceipt> {
        aiperf_core::model::report::export_config::apply_resolved_sessions(
            self.export,
            &committed.resolved_sessions,
        );
        let _ = std::fs::create_dir_all(self.export_dir);
        aiperf_core::oracle_log!(ExportingAllRecords);
        // Trusted debug-build test opt-in: hold this post-commit boundary for a
        // bounded interval so a real signal can race export deterministically.
        #[cfg(debug_assertions)]
        if let Ok(delay) = std::env::var("AIPERF_TEST_EXPORT_PAUSE_MS")
            && let Ok(delay_ms @ 1..=1000) = delay.parse::<u64>()
        {
            tracing::warn!("trusted test export gate entered");
            std::thread::sleep(std::time::Duration::from_millis(delay_ms));
        }
        let mut summary_observation = aiperf_results::export::summary_observation(
            &committed.native_report,
            self.export.visibility,
        );
        summary_observation.dataset_provenance = self
            .export
            .genai_perf
            .envelope
            .metadata
            .get("dataset")
            .cloned();
        summary_observation.submission = aiperf_results::export::genai_perf::run_submission_inputs(
            &committed.native_report,
            &self.export.genai_perf.envelope,
        );
        // The oracle returns before ExporterManager for both an empty
        // profiling result list and a zero-success tally with errors. The
        // committed native report and streaming record lanes remain available
        // for diagnosis, but no final summary or console export is produced.
        let exports_results = !committed
            .run_outcome_failure
            .as_ref()
            .is_some_and(|failure| failure.skips_oracle_result_export());
        if !exports_results
            && self.export.parquet.enabled
            && !self.export.parquet.preserve_wire
            && let Some(artifact_dir) = self.report_path.parent()
        {
            aiperf_results::report::io::server_metrics_parquet_wire::remove_server_metrics_parquet_wire(
                &artifact_dir.join(
                    aiperf_results::report::io::server_metrics_parquet_wire::SERVER_METRICS_PARQUET_WIRE_FILENAME,
                ),
                false,
            );
        }
        let outcomes = if exports_results {
            self.exporters
                .run_collect(&committed.native_report, self.export_dir, self.export)
        } else {
            Vec::new()
        };
        let failed_exporters = self.exporters.failed_primary_exporters(&outcomes);
        let console_summary = if exports_results {
            crate::capture::execute::console_summary::console_summary(
                &committed.native_report,
                self.export,
                &outcomes,
            )
        } else {
            None
        };
        for outcome in outcomes.iter().filter(|outcome| !outcome.success) {
            tracing::debug!(
                registration_id = %outcome.registration_id,
                exporter = %outcome.descriptor_id,
                error = outcome.error_message.as_deref().unwrap_or("unknown"),
                "exporter outcome recorded as failed"
            );
        }
        let mut run_metadata = committed.run_metadata;
        crate::runtime::registry::record_summary_metadata(
            &committed.native_report.summary,
            &mut run_metadata,
        );
        Ok(PreparedRunReceipt {
            was_cancelled: committed.native_report.summary.was_cancelled,
            summary_observation,
            run_metadata,
            run_outcome_failure: committed.run_outcome_failure,
            deferred_execution_failure: committed.deferred_execution_failure,
            profile_metric_coverage_failed: committed.profile_metric_coverage_failed,
            // The execution owner sets this from the run's server-metrics
            // state after finalization; the transaction has no view of it.
            server_metrics_collection_stopped: false,
            failed_exporters,
            console_summary,
        })
    }
}

/// Attach terminal replay completeness without hiding any earlier violation.
pub(crate) fn apply_replay_completion_outcome(
    envelope: &mut aiperf_core::model::report::export_config::GenaiPerfEnvelope,
    complete: Option<bool>,
) {
    if complete != Some(false) {
        return;
    }
    if let Some(submission) = &mut envelope.submission {
        submission.invalidate("incomplete_replay");
        let reasons = &mut envelope.runtime_submission_invalid_reasons;
        if !reasons.iter().any(|reason| reason == "incomplete_replay") {
            reasons.push("incomplete_replay".to_owned());
        }
    }
}

/// Attach scheduler-owned coverage and static scenario outcomes before export.
fn attach_submission_inputs(
    export: &mut aiperf_core::model::report::export_config::ExportConfig,
    agentx_fast: bool,
    scenario_submission: Option<&aiperf_core::model::report::aggregate_output::ScenarioSubmission>,
    recorded_replay_provenance: Option<&aiperf_workloads::plan::RecordedReplayProvenanceFacts>,
    recorded_replay_complete: Option<bool>,
    coverage: &[aiperf_core::model::metrics::ProfileMetricDurationCoverage],
) -> Result<()> {
    let envelope = &mut export.genai_perf.envelope;
    if !coverage.is_empty() {
        envelope.metadata.insert(
            "metric_duration_coverage".into(),
            serde_json::to_value(coverage)?,
        );
    }
    if let Some(submission) = &mut envelope.submission {
        crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
            scenario_submission,
            recorded_replay_provenance,
        )
        .apply_to_submission(submission);
        if agentx_fast {
            submission.invalidate("agentx_fast");
            submission.invalidate("non_comparable");
        }
    }
    apply_replay_completion_outcome(envelope, recorded_replay_complete);
    Ok(())
}

#[cfg(test)]
#[derive(Debug)]
struct ReportPersistenceFailure {
    code: &'static str,
    message: String,
}

/// One completed report-persistence pass.
#[cfg(test)]
#[derive(Debug)]
struct PersistedReport {
    run_metadata: BTreeMap<String, String>,
}

#[cfg(test)]
thread_local! {
    /// Ordered persistence milestones observed by the in-module ordering tests.
    static REPORT_MILESTONES: std::cell::RefCell<Option<std::rc::Rc<std::cell::RefCell<Vec<&'static str>>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Record one ordered report-persistence milestone.
///
/// The ordering this module owes its caller — durable rename, then the
/// commit hook, then the lease release the hook's consumption performs — is
/// only observable as a sequence, so the ordering test installs a recorder
/// here. The upstream final generation and leased compaction complete before
/// the prepared outcome reaches this module and are not instrumented here;
/// neither is the cross-boundary sidecar release in `execute::entrypoints`.
/// Non-test builds compile the call away.
#[cfg(test)]
fn record_milestone(name: &'static str) {
    REPORT_MILESTONES.with(|slot| {
        if let Some(events) = slot.borrow().as_ref() {
            events.borrow_mut().push(name);
        }
    });
}

#[cfg(not(test))]
#[inline]
const fn record_milestone(_name: &'static str) {}

/// Persist the authoritative report and close the report lease in order.
///
/// The committed final generation and its leased compaction happen before the
/// prepared outcome reaches here; this function continues the same order with
/// the durable rename, the synchronous commit hook, and the lease release the
/// hook performs. A failure is returned to the caller with nothing rolled
/// back: a failed write or rename never reaches the commit hook, while a
/// failed commit hook leaves the written report exactly as the barrier
/// committed it.
#[cfg(test)]
async fn persist_prepared_report(
    outcome: PreparedRunOutcome,
    report_run_metadata: ReportRunMetadata,
    report_path: &Path,
    artifact_dir: &Path,
    export: &aiperf_core::model::report::export_config::ExportConfig,
    exporters: &aiperf_results::export::ExporterRegistry,
) -> std::result::Result<PersistedReport, ReportPersistenceFailure> {
    if report_path.exists() {
        return Err(ReportPersistenceFailure {
            code: "report_target_exists",
            message: format!(
                "native-v2 report target already exists: {}",
                report_path.display()
            ),
        });
    }
    let PreparedRunOutcome {
        native_report,
        resolved_sessions: _,
        report_facts,
        recorded_replay_complete: _,
        run_metadata,
        report_commit,
        deferred_execution_failure: _,
    } = outcome;
    aiperf_core::oracle_log!(ProcessingRecordsResults);
    let written = finalize_and_write_native_report_json(
        native_report,
        report_run_metadata,
        report_facts,
        report_path,
    )
    .map_err(|error| ReportPersistenceFailure {
        code: "reporting_failed",
        message: format!("{error:#}"),
    });

    let finalized = written?;

    record_milestone("report_rename");
    // Same demotion as the prepared-commit path above.
    tracing::debug!(report = %report_path.display(), "Report written");
    // The native-v2 report is authoritative; optional side outputs are
    // best-effort and never fail the run.
    // `AIPERF_EXPORT_SUBDIR` redirects sink outputs for parity checks.
    let export_dir = export_artifact_dir(artifact_dir);
    let _ = std::fs::create_dir_all(&export_dir);
    tracing::info!("Exporting all records");
    // The report JSON is already written and renamed above; the outcomes are
    // observational only, so a failed sink never reaches back into the report.
    let outcomes = exporters.run_collect(&finalized, &export_dir, export);
    for outcome in outcomes.iter().filter(|outcome| !outcome.success) {
        tracing::debug!(
            registration_id = %outcome.registration_id,
            exporter = %outcome.descriptor_id,
            error = outcome.error_message.as_deref().unwrap_or("unknown"),
            "exporter outcome recorded as failed"
        );
    }
    if let Some(report_commit) = report_commit {
        report_commit
            .commit()
            .map_err(|error| ReportPersistenceFailure {
                code: "report_commit_failed",
                message: format!("post-persistence report lifecycle commit failed: {error:#}"),
            })?;
    }
    Ok(PersistedReport { run_metadata })
}

fn validate_distribution_id(value: &str) -> Result<()> {
    let digest = value.strip_prefix("blake3:").unwrap_or_default();
    ensure!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "runner distribution_id must use blake3: followed by 64 lowercase hexadecimal digits"
    );
    Ok(())
}

/// Whether an operator cancellation supersedes the run's outcome failure.
///
/// A run cut short by cancellation is not judged against its whole plan, so a
/// request-tally failure (`no_requests_completed`, `all_requests_cancelled`) or
/// a plan-fidelity violation is superseded and the run ends `cancelled` with
/// exit 130 rather than `failed` with exit 1.
///
/// An operational failure is deliberately *not* superseded. A profile-coverage
/// failure describes a defect in the run itself, and any other failure code is
/// a real fault, so neither is excused by the cancellation.
fn cancellation_supersedes_outcome_failure(
    was_cancelled: bool,
    profile_metric_coverage_failed: bool,
    run_outcome_failure: Option<&aiperf_core::model::report::report_view::RequestOutcomeFailure>,
) -> bool {
    was_cancelled
        && !profile_metric_coverage_failed
        && run_outcome_failure.is_none_or(|failure| {
            matches!(
                failure.code,
                "no_requests_completed"
                    | "all_requests_cancelled"
                    | "all_requests_failed"
                    | "all_requests_failed_or_cancelled"
                    | aiperf_core::model::report::report_view::PLAN_FIDELITY_GATE_FAILED
            )
        })
}

fn cancellation_failure(
    operation: OperationV2,
    distribution_id: String,
    benchmark_id: Option<String>,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    let mut result = failure(
        operation,
        distribution_id,
        benchmark_id,
        FailureStageV2::Execution,
        "cancelled",
        "direct engine cancelled",
        if operation == OperationV2::Execute {
            130
        } else {
            1
        },
        sequencer,
    );
    // This cancellation stopped the run before a report was committed, so no
    // profiling record exists. Mark it for the public parent's no-results
    // guard, which cannot infer zero records from an absent summary (a lost
    // terminal or a distributed drain failure also has no summary). A
    // cancellation that arrives after requests completed but before
    // commitment reaches this same arm (a request-replay run, for example);
    // it also commits no report and produces no summary.
    if operation == OperationV2::Execute
        && let ResponseV2::Terminal(terminal) = &mut result.response
    {
        terminal
            .run_metadata
            .insert(NO_PROFILE_RESULTS_METADATA.to_owned(), "true".to_owned());
    }
    result
}

/// Union independently restored exact credential provenance into every
/// validated endpoint profile's config, once at preparation.
///
/// After this, each worker-local endpoint binding's `secret_values()` carries
/// the restored values (benign-named headers, URL components, body extras)
/// alongside its name-recollected ones, so request errors and raw record
/// exports redact them without any per-request re-union.
fn merge_restored_secret_provenance(
    endpoint_profiles: &mut [ValidatedEndpointProfileV2],
    secret_values: &aiperf_core::model::exchange::redact::SecretValues,
) {
    if secret_values.is_empty() {
        return;
    }
    for profile in endpoint_profiles {
        profile.config.merge_restored_secret_values(secret_values);
    }
}

#[allow(clippy::too_many_arguments)]
fn failure(
    operation: OperationV2,
    distribution_id: String,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    code: &str,
    message: impl Into<String>,
    exit_code: i32,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    if operation == OperationV2::Validate {
        ProcessResultV2 {
            response: ResponseV2::Validation(RunValidationV2 {
                protocol_version: PROTOCOL_V2,
                event: "run_validation",
                benchmark_id,
                success: false,
                completeness: ValidationCompletenessV2::Static,
                deferred_checks: Vec::new(),
                errors: vec![diagnostic(code, message)],
            }),
            exit_code,
        }
    } else {
        terminal_failure(
            distribution_id,
            benchmark_id,
            stage,
            code,
            message,
            exit_code,
            sequencer,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn failure_with_path(
    operation: OperationV2,
    distribution_id: String,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    code: &str,
    message: impl Into<String>,
    path: Option<&str>,
    exit_code: i32,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    let message = message.into();
    if operation != OperationV2::Validate {
        return terminal_failure(
            distribution_id,
            benchmark_id,
            stage,
            code,
            message,
            exit_code,
            sequencer,
        );
    }
    ProcessResultV2 {
        response: ResponseV2::Validation(RunValidationV2 {
            protocol_version: PROTOCOL_V2,
            event: "run_validation",
            benchmark_id,
            success: false,
            completeness: ValidationCompletenessV2::Static,
            deferred_checks: Vec::new(),
            errors: vec![DiagnosticV2 {
                code: code.to_owned(),
                message: redact_diagnostic(message),
                path: path.map(str::to_owned),
            }],
        }),
        exit_code,
    }
}

#[allow(clippy::too_many_arguments)]
fn terminal_failure(
    distribution_id: String,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    code: &str,
    message: impl Into<String>,
    exit_code: i32,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    terminal_failure_with_artifacts(
        distribution_id,
        benchmark_id,
        stage,
        code,
        message,
        Vec::new(),
        exit_code,
        sequencer,
    )
}

fn committed_failure_run_metadata(error: &anyhow::Error) -> BTreeMap<String, String> {
    error
        .downcast_ref::<CommittedReportFailureMetadata>()
        .map(|metadata| metadata.run_metadata.clone())
        .or_else(|| {
            error
                .downcast_ref::<PostCommitReportFailure>()
                .map(|failure| failure.run_metadata.clone())
        })
        .unwrap_or_default()
}

/// Derive a terminal failure's outcome and exit code as one inseparable pair.
///
/// `cancelled` is the one failure code whose outcome carries an exit-code
/// contract: a cancelled failure built in this module exits `130`. The failure
/// constructors below therefore own that code whenever the mapping selects it
/// and ignore the caller-supplied value, so the mapping cannot emit `Cancelled`
/// with a non-`130` exit. A non-cancelled failure keeps the caller's code
/// unchanged.
///
/// This is the SIGINT identity only. A cancellation the runner derives from a
/// forwarded signal carries that signal's identity instead (`143` for SIGTERM), and is built by
/// the API crate's signal-aware terminal path, not by these constructors.
fn failure_outcome_and_exit_code(code: &str, exit_code: i32) -> (RunOutcomeV2, i32) {
    if code == "cancelled" {
        (RunOutcomeV2::Cancelled, 130)
    } else {
        (RunOutcomeV2::Failed, exit_code)
    }
}

/// Build the post-report terminal for a failure that happened after the report
/// was committed.
///
/// The failure carries [`FailureStageV2::Reporting`] because that is where these
/// failures occur. A `cancelled` code is still paired by
/// [`failure_outcome_and_exit_code`] like anywhere else, but a cancelled
/// terminal is expected to carry the execution stage, so this constructor is not
/// a valid producer for cancellation; the only codes it is called with are the
/// reporting-failure ones.
fn terminal_failure_after_report(
    benchmark_id: Option<String>,
    report_path: &Path,
    code: &str,
    message: impl Into<String>,
    run_metadata: BTreeMap<String, String>,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    let (outcome, exit_code) = failure_outcome_and_exit_code(code, 1);
    ProcessResultV2 {
        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome,
            success: false,
            report_path: Some(report_path.to_path_buf()),
            summary_observation: None,
            stage: Some(FailureStageV2::Reporting),
            errors: vec![diagnostic(code, message)],
            diagnostic_artifacts: Vec::new(),
            run_metadata,
        })),
        exit_code,
    }
}

#[cfg(test)]
mod partial_export_metadata_tests {
    use super::*;

    #[test]
    fn partial_export_failure_terminal_preserves_runtime_metadata() {
        let result = terminal_failure_after_report(
            Some("bench".to_owned()),
            Path::new("/tmp/aiperf-v2.json"),
            "export_failed",
            "primary exporter failed",
            BTreeMap::from([
                (
                    aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA.to_owned(),
                    "1700000000000000000".to_owned(),
                ),
                (
                    aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA.to_owned(),
                    "worker group 1 evicted".to_owned(),
                ),
            ]),
            &Sequencer::new(),
        );
        let ResponseV2::Terminal(terminal) = result.response else {
            panic!("expected terminal response");
        };
        assert_eq!(
            terminal.run_metadata[aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA],
            "1700000000000000000"
        );
        assert_eq!(
            terminal.run_metadata[aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA],
            "worker group 1 evicted"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn terminal_failure_with_artifacts(
    _distribution_id: String,
    benchmark_id: Option<String>,
    stage: FailureStageV2,
    code: &str,
    message: impl Into<String>,
    diagnostic_artifacts: Vec<aiperf_core::protocol::runner_v2::RunDiagnosticArtifactV2>,
    exit_code: i32,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    let (outcome, exit_code) = failure_outcome_and_exit_code(code, exit_code);
    ProcessResultV2 {
        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome,
            success: false,
            report_path: None,
            summary_observation: None,
            stage: Some(stage),
            errors: vec![diagnostic(code, message)],
            diagnostic_artifacts,
            run_metadata: BTreeMap::new(),
        })),
        exit_code,
    }
}

fn cancelled_receipt_terminal(
    receipt: PreparedRunReceipt,
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    report_path: PathBuf,
    benchmark_id: Option<String>,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    let mut errors = vec![diagnostic("cancelled", "run cancelled early")];
    if !receipt.failed_exporters.is_empty() {
        errors.push(diagnostic(
            "export_failed",
            format!(
                "primary exporter(s) also failed: {}",
                receipt.failed_exporters.join(", ")
            ),
        ));
    }
    #[cfg(feature = "distributed")]
    let is_worker =
        aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_some();
    #[cfg(not(feature = "distributed"))]
    let is_worker = false;
    // The oracle publishes no readiness marker when its no-results or
    // zero-success guard returns before the exporter plane.
    let publishes_results = !receipt
        .run_outcome_failure
        .as_ref()
        .is_some_and(|failure| failure.skips_oracle_result_export());
    let mut run_metadata = receipt.run_metadata;
    if receipt
        .run_outcome_failure
        .as_ref()
        .is_some_and(|failure| failure.code == "no_requests_completed")
    {
        // The committed report has zero profiling records. Mark it explicitly
        // so the public parent's no-results guard does not have to infer it
        // from a summary that may be absent for other reasons.
        run_metadata.insert(NO_PROFILE_RESULTS_METADATA.to_owned(), "true".to_owned());
    }
    if !is_worker
        && publishes_results
        && let Err(error) = results_root.commit_cancelled_ready_marker(&receipt.failed_exporters)
    {
        errors.push(diagnostic(
            "results_ready_marker_failed",
            format!("cancelled results marker publication failed: {error:#}"),
        ));
    }
    ProcessResultV2 {
        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome: RunOutcomeV2::Cancelled,
            success: false,
            report_path: Some(report_path),
            summary_observation: Some(receipt.summary_observation),
            stage: Some(FailureStageV2::Execution),
            errors,
            diagnostic_artifacts: Vec::new(),
            run_metadata,
        })),
        exit_code: 130,
    }
}

/// Publish complete readiness for a committed run unless it is a worker slice
/// or the oracle's no-results/zero-success guard suppresses final exports
/// (`RequestOutcomeFailure::skips_oracle_result_export`). Operational and
/// coverage verdicts retain committed, exported artifact availability.
fn commit_complete_results_marker(
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    outcome: RunOutcomeV2,
    terminal_error: Option<&str>,
    run_outcome_failure: Option<&aiperf_core::model::report::report_view::RequestOutcomeFailure>,
    is_distributed_worker: bool,
) -> anyhow::Result<bool> {
    if is_distributed_worker
        || run_outcome_failure.is_some_and(|failure| failure.skips_oracle_result_export())
    {
        return Ok(false);
    }
    results_root.commit_ready_marker(aiperf_core::fsio::results_root::ResultsReadyAttestation {
        outcome,
        terminal_error,
        failed_exporters: &[],
    })?;
    Ok(true)
}

fn commit_receipt_partial_marker(
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    receipt: &PreparedRunReceipt,
) -> anyhow::Result<PathBuf> {
    results_root.commit_partial_ready_marker(&receipt.failed_exporters, receipt.was_cancelled)
}

fn partial_execution_failure_terminal(
    receipt: PreparedRunReceipt,
    failure: crate::kernel::prepared_run::DeferredExecutionFailure,
    report_path: &Path,
    benchmark_id: Option<String>,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    let mut errors = vec![diagnostic("execution_failed", failure.message)];
    if !receipt.failed_exporters.is_empty() {
        errors.push(diagnostic(
            "export_failed",
            format!(
                "primary exporter(s) also failed: {}",
                receipt.failed_exporters.join(", "),
            ),
        ));
    }
    ProcessResultV2 {
        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome: RunOutcomeV2::Failed,
            success: false,
            report_path: Some(report_path.to_path_buf()),
            summary_observation: Some(receipt.summary_observation),
            stage: Some(FailureStageV2::Execution),
            errors,
            diagnostic_artifacts: Vec::new(),
            run_metadata: receipt.run_metadata,
        })),
        exit_code: 1,
    }
}

/// Owned terminal values consumed by whichever partial-readiness arm returns.
struct PartialReadyTerminal<'a> {
    summary_observation: aiperf_core::model::report::aggregate_output::RunSummaryObservation,
    run_metadata: BTreeMap<String, String>,
    benchmark_id: Option<String>,
    report_path: &'a Path,
}

/// Publish the telemetry partial marker before any coverage verdict. Only a
/// telemetry-only terminal may return immediately; combined failures continue
/// into the coverage arm after readiness is committed.
fn publish_stopped_partial_before_coverage(
    server_metrics_collection_stopped: bool,
    run_outcome_failure: Option<&aiperf_core::model::report::report_view::RequestOutcomeFailure>,
    profile_metric_coverage_failed: Option<&[String]>,
    results_root: &aiperf_core::fsio::results_root::PreparedResultsRoot,
    is_distributed_worker: bool,
    terminal: PartialReadyTerminal<'_>,
    sequencer: &Sequencer,
) -> Option<ProcessResultV2> {
    let PartialReadyTerminal {
        summary_observation,
        run_metadata,
        benchmark_id,
        report_path,
    } = terminal;
    if run_outcome_failure.is_some_and(|failure| failure.skips_oracle_result_export())
        || !server_metrics_collection_stopped
        || is_distributed_worker
    {
        return None;
    }
    if let Err(error) = results_root
        .commit_partial_ready_marker(&["server_metrics_collection_stopped".to_owned()], false)
    {
        return Some(terminal_failure_after_report(
            benchmark_id,
            report_path,
            "results_ready_marker_failed",
            format!("partial results marker publication failed: {error:#}"),
            run_metadata,
            sequencer,
        ));
    }
    if run_outcome_failure.is_none() && profile_metric_coverage_failed.is_none() {
        return Some(server_metrics_collection_stopped_terminal(
            summary_observation,
            run_metadata,
            report_path,
            benchmark_id,
            sequencer,
        ));
    }
    None
}

/// Terminal for a run whose server-metrics collection stopped on a
/// retained-history resource failure.
///
/// The report is complete and authoritative, but the oracle records
/// `SERVER_METRICS_COLLECTION_STOPPED` as a run-level exit error, so the
/// outcome is `Failed` with a non-zero exit status.
fn server_metrics_collection_stopped_terminal(
    summary_observation: aiperf_core::model::report::aggregate_output::RunSummaryObservation,
    run_metadata: BTreeMap<String, String>,
    report_path: &Path,
    benchmark_id: Option<String>,
    sequencer: &Sequencer,
) -> ProcessResultV2 {
    ProcessResultV2 {
        response: ResponseV2::Terminal(Box::new(RunTerminalV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::RunTerminal,
            sequence: sequencer.next(),
            benchmark_id,
            outcome: RunOutcomeV2::Failed,
            success: false,
            report_path: Some(report_path.to_path_buf()),
            summary_observation: Some(summary_observation),
            stage: Some(FailureStageV2::Execution),
            errors: vec![diagnostic(
                "server_metrics_collection_stopped",
                "Server metrics collection stopped after a retained-history resource \
                 failure. Inference request processing and export completed; server metrics \
                 are incomplete.",
            )],
            diagnostic_artifacts: Vec::new(),
            run_metadata,
        })),
        exit_code: 1,
    }
}

fn diagnostic(code: &str, message: impl Into<String>) -> DiagnosticV2 {
    DiagnosticV2 {
        code: code.to_owned(),
        message: redact_diagnostic(message.into()),
        path: None,
    }
}

#[cfg(test)]
#[allow(dead_code)]
mod tests;
