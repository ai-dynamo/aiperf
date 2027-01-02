// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native run specification, plan types, and validation for one resolved benchmark run.

use crate::phase::execute::dataset_build::NativeConversationSourceFactory;
use aiperf_core::config::model::rate_series::{RateSeriesPoint, validate_points};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::metrics::captured::InputSession;
use aiperf_core::rng::RngRoot;
#[cfg(test)]
use aiperf_results::records::write_inputs_json;
use aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding;
use anyhow::ensure;
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use std::sync::Arc;
#[cfg(test)]
use std::{cell::RefCell, path::Path};
use std::{path::PathBuf, rc::Rc};
#[cfg(test)]
use {
    crate::phase::execute::dataset_build::PreparedNativeConversationSourceFactory,
    crate::phase::execute::dataset_build::build_native_scheduled_phase_plan_with_source_factory,
    aiperf_workloads::input::dataset_builders::FileDatasetBuildContext,
    aiperf_workloads::input::dataset_builders::SyntheticDatasetBuildContext,
    aiperf_workloads::input::dataset_builders::build_file_dataset,
    aiperf_workloads::input::dataset_builders::build_synthetic_dataset,
    aiperf_workloads::input::dataset_input::FileDatasetSpec,
    aiperf_workloads::multiturn::ConversationSource,
    aiperf_workloads::multiturn::PreparedTurnEndpointResolver,
    aiperf_workloads::multiturn::RunScopedSampler,
};
// Reached only through `tests.rs`'s `use super::*` — the gRPC-only test at
// `tests.rs:13` is the sole user. Gated on `grpc` rather than `execution`
// because that pairing is what actually compiles: with `execution` but without
// `grpc` the import is unused and `-D warnings` rejects it, and with `grpc` but
// without the import the test fails to resolve the type. Dropping it on the
// strength of a grep of this file alone breaks the feature build — the use is
// one module away.
#[cfg(all(test, feature = "grpc"))]
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use {
    crate::phase::execute::sharding::ShardedShared, aiperf_core::config::model::DispatchMode,
    aiperf_core::protocol::protocol_dto::AdaptiveControlVariableSpec,
    aiperf_core::protocol::protocol_dto::PhaseSpec, aiperf_results::accuracy::AccuracyEvaluator,
    aiperf_workloads::adaptive::SlotPool,
    aiperf_workloads::scheduled_phase::ScheduledPhaseResources,
    aiperf_workloads::scheduled_phase::SlotPoolPhaseResources,
};

/// Admission resources shared by every phase in one scheduled run.
///
/// The same value is consumed by online HTTP and in-process offline adapters,
/// keeping cross-phase slot debt and adaptive actuator ownership above the
/// backend/clock seam.
pub struct NativeScheduledResources {
    /// One worker-local run mint shared across every phase; absolute lane
    /// coordinates separate the worker grid without a hot-path global lock.
    pub identity_mint: Rc<std::cell::RefCell<aiperf_core::dispatch::identity::IdentityMint>>,
    /// Once-per-run disclosure; pacing counters and deadlines remain worker-local.
    pub connect_backoff_notice: Arc<std::sync::atomic::AtomicBool>,
    pub session: Option<Rc<SlotPool>>,
    pub prefill: Option<Rc<SlotPool>>,
    pub phase: Rc<dyn ScheduledPhaseResources>,
    pub fixed_schedule_origin:
        Option<Arc<aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin>>,
    pub marker_frontiers: Arc<aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers>,
    pub marker_participant: usize,
    /// Per-thread arrival stagger for this phase under `independent` dispatch,
    /// applied by the request-rate workload on top of the phase start so the
    /// `W` sliced per-thread streams interleave on the single-issuer grid
    /// instead of firing in coincident batches. `0` under every other dispatch
    /// mode, on non-rate phases, and on the single-thread coordinator path.
    /// See [`crate::phase::sharded_scheduled::independent_arrival_stagger_ns`].
    pub rate_stagger_ns: i64,
    /// Live `adaptive_window` publication for adaptive phases (`None` off the
    /// single-thread live path).
    pub adaptive_live: Option<super::adaptive_live::AdaptiveLivePublisher>,
    /// The run's already captured UTC pairing on the raw scheduling clock.
    pub run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    /// Actual independent multi-worker topology, including the zero-stagger shard.
    pub has_independent_peers: bool,
}

/// Select one phase's admission resources for one worker thread.
///
/// Every phase reuses the run's cross-phase-persistent `shared_resources` (one
/// `SlotPool` reused, resized via `set_limit`, across every phase so a seamless
/// non-warmup handoff keeps its session guards live); this adds the
/// per-thread, per-phase pacing inputs.
///
/// `shard_id` is this worker thread's index in the worker group. `phase` is
/// already thread-sliced ([`crate::phase::sharded_scheduled::slice_phase_for_thread`]),
/// so under `Independent` its `rate` is the per-thread `rate / workers` the
/// stagger helper expects.
pub fn phase_scheduled_resources(
    phase_index: usize,
    phase: &PhaseSpec,
    shard_id: usize,
    shared: &ShardedShared,
    shared_resources: &NativeScheduledResources,
) -> NativeScheduledResources {
    // Under `Independent` a rate phase paces locally off its sliced rate, so
    // each thread shifts its schedule forward by `shard_id`-sized steps of one
    // thread-period to interleave the `W` coincident streams. Computed for the
    // rate variants only: `Concurrency` authors no rate, and `UserCentric`
    // already spreads its user population across virtual history. `0` under
    // `Centralized`.
    let rate_stagger_ns = match phase {
        PhaseSpec::Poisson { rate, .. }
        | PhaseSpec::NeymanScott { rate, .. }
        | PhaseSpec::BartlettLewis { rate, .. }
        | PhaseSpec::Cox { rate, .. }
        | PhaseSpec::Constant { rate, .. }
        | PhaseSpec::Gamma { rate, .. } => {
            crate::phase::sharded_scheduled::independent_arrival_stagger_ns(
                shared.dispatch_mode,
                shared.workers,
                shard_id,
                *rate,
            )
        }
        _ => 0,
    };
    let has_independent_peers =
        matches!(shared.dispatch_mode, DispatchMode::Independent) && shared.workers > 1;
    NativeScheduledResources {
        identity_mint: shared_resources.identity_mint.clone(),
        connect_backoff_notice: shared.connect_backoff_notice.clone(),
        session: shared_resources.session.clone(),
        prefill: shared_resources.prefill.clone(),
        phase: shared_resources.phase.clone(),
        fixed_schedule_origin: shared.fixed_schedule_origins.get(&phase_index).cloned(),
        marker_frontiers: shared.marker_frontiers.clone(),
        marker_participant: shard_id,
        rate_stagger_ns,
        has_independent_peers,
        adaptive_live: None,
        run_utc_anchor: shared_resources.run_utc_anchor,
    }
}

/// Construct run-wide scheduled admission resources from authored phase
/// policy without selecting a transport or clock implementation.
pub fn native_scheduled_resources(phases: &[PhaseSpec]) -> NativeScheduledResources {
    // Fixed-schedule replay admits through both caps too (the oracle's
    // `issue_credit`), so its pools are built like a paced phase's.
    // Seed persistent pools from the first resolved authored cap, not an
    // arbitrary permit. Adaptive-only pools with no authored cap start closed
    // until phase configuration supplies their initial control value. Later
    // phases still resize the same pool so seamless guards retain their debt.
    let session = phases
        .iter()
        .any(|phase| {
            (phase.request_arrival().is_some() || matches!(phase, PhaseSpec::FixedSchedule { .. }))
                && (phase.concurrency().is_some()
                    || phase
                        .common()
                        .adaptive_scale
                        .as_ref()
                        .is_some_and(|adaptive| {
                            matches!(
                                adaptive.control_variable,
                                AdaptiveControlVariableSpec::Concurrency
                            )
                        }))
        })
        .then(|| {
            Rc::new(SlotPool::new(
                phases.iter().find_map(PhaseSpec::concurrency).unwrap_or(0),
            ))
        });
    let prefill = phases
        .iter()
        .any(|phase| {
            (phase.request_arrival().is_some() || matches!(phase, PhaseSpec::FixedSchedule { .. }))
                && (phase.common().prefill_concurrency.is_some()
                    || phase
                        .common()
                        .adaptive_scale
                        .as_ref()
                        .is_some_and(|adaptive| {
                            matches!(
                                adaptive.control_variable,
                                AdaptiveControlVariableSpec::PrefillConcurrency
                            )
                        }))
        })
        .then(|| {
            Rc::new(SlotPool::new(
                phases
                    .iter()
                    .find_map(|phase| phase.common().prefill_concurrency)
                    .unwrap_or(0),
            ))
        });
    let phase: Rc<dyn ScheduledPhaseResources> = Rc::new(SlotPoolPhaseResources::new(
        session.clone(),
        prefill.clone(),
    ));
    NativeScheduledResources {
        identity_mint: Default::default(),
        connect_backoff_notice: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        session,
        prefill,
        phase,
        fixed_schedule_origin: None,
        marker_frontiers: aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(
            phases.len(),
            1,
            None,
        ),
        marker_participant: 0,
        // One issuer is already the single-issuer grid; no stagger to apply.
        rate_stagger_ns: 0,
        has_independent_peers: false,
        adaptive_live: None,
        run_utc_anchor: None,
    }
}

/// Native-only execution state attached to a canonical workload plan.
#[derive(Default)]
pub struct NativeWorkloadPlanExtension {
    /// Selected transport binding (`cfg.transport.type`), resolved at prepare
    /// time for every native `RequestExecutor` run.
    pub transport: Option<Arc<dyn crate::request::native_transport::NativeTransportExecution>>,
}

/// The native canonical dataset plan, with engine-owned accuracy construction.
pub(crate) type NativeDatasetPlan =
    aiperf_workloads::plan::CanonicalDatasetPlan<NativeStaticAccuracyPlan>;

/// The native canonical workload plan, with engine-owned execution extensions.
pub(crate) type NativeWorkloadPlan = aiperf_workloads::plan::CanonicalWorkloadPlan<
    NativeStaticAccuracyPlan,
    NativeWorkloadPlanExtension,
>;

/// Process launch parameters for one static-accuracy evaluator.
#[derive(Clone, Debug)]
pub struct StaticAccuracyEvaluatorProcessSpec {
    /// Declared Python interpreter used to launch the evaluator.
    ///
    /// A path or a bare program name resolved through `PATH`. The launch
    /// prefers `AIPERF_ACCURACY_PYTHON` and falls back to this value, whose
    /// documented default is `python`.
    pub python_executable: PathBuf,
    /// Importable evaluator worker module.
    pub worker_module: String,
    /// The run's authored grading-engine selection.
    /// `None` means the author omitted it; the native evaluator resolves the
    /// per-grader default at load: native where the Rust grader is proven
    /// equivalent to the oracle or the python engine cannot serve it,
    /// otherwise the Python AIPerf-backed `python` engine.
    pub grader_engine: Option<aiperf_core::model::metrics::GraderEngine>,
    /// Whether the `python` engine's grade/v1 pool starts at load: the run path starts it (pre-dispatch refusal); the
    /// prepared-input archive path never grades and skips it.
    pub grader_pool_start: crate::capture::accuracy::native::GraderPoolStart,
}

impl StaticAccuracyEvaluatorProcessSpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.python_executable.as_os_str().is_empty(),
            "accuracy python_executable cannot be empty"
        );
        ensure!(
            !self.worker_module.trim().is_empty(),
            "accuracy worker_module cannot be empty"
        );
        Ok(())
    }
}

/// Construction seam for the canonical static-accuracy evaluator.
///
/// Application composition supplies the evaluator authority. Distributions can
/// inject a supervised, remote, or embedded evaluator without changing benchmark
/// loading, scheduling, grading, or report composition.
#[async_trait(?Send)]
pub trait StaticAccuracyEvaluatorFactory: Send + Sync {
    /// Start and negotiate exactly one evaluator instance.
    async fn spawn(
        &self,
        process: &StaticAccuracyEvaluatorProcessSpec,
    ) -> Result<Box<dyn AccuracyEvaluator>>;
}

/// Protocol-neutral static evaluator selection and benchmark-load policy.
pub struct NativeStaticAccuracyPlan {
    pub benchmark: String,
    pub tasks: Option<Vec<String>>,
    pub n_shots: Option<usize>,
    pub enable_cot: Option<bool>,
    pub grader: Option<String>,
    pub system_prompt: Option<String>,
    pub verbose: bool,
    pub process: StaticAccuracyEvaluatorProcessSpec,
    pub evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
    /// Private, source-independent grading input restored from an archive.
    pub prepared: Option<Arc<aiperf_results::accuracy::protocol::EvaluatorPreparedArchive>>,
}

impl NativeStaticAccuracyPlan {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.benchmark.trim().is_empty(),
            "accuracy benchmark cannot be empty"
        );
        self.process.validate()
    }
}

/// A side-channel subsystem that samples over the profiling window requires
/// at least one profiling phase to anchor to.
pub fn require_single_profiling_phase(request: &NativeWorkloadPlan, subsystem: &str) -> Result<()> {
    ensure!(
        request
            .phases
            .iter()
            .any(|phase| !phase.common().exclude_from_results),
        "{subsystem} requires at least one profiling phase"
    );
    Ok(())
}

/// Wire-level `rate_series` validation for one phase. The oracle authors the
/// field only on `RatePhaseConfig`, so a series on any other phase type is a
/// structural unknown-field failure there; the wire's shared `PhaseCommonSpec`
/// cannot express that, so the engine rejects the combination explicitly. The
/// shared point validator is the fail-closed backstop for hand-authored plans.
fn validate_phase_rate_series(index: usize, phase: &PhaseSpec) -> Result<()> {
    let Some(series) = &phase.common().rate_series else {
        return Ok(());
    };
    ensure!(
        !matches!(phase, PhaseSpec::UserCentric { .. }),
        "user-centric phases do not support rate_series"
    );
    ensure!(
        matches!(
            phase,
            PhaseSpec::Poisson { .. }
                | PhaseSpec::NeymanScott { .. }
                | PhaseSpec::BartlettLewis { .. }
                | PhaseSpec::Cox { .. }
                | PhaseSpec::Gamma { .. }
                | PhaseSpec::Constant { .. }
        ),
        "phase {index} rate_series requires a rate-controlled phase type"
    );
    let points = series
        .points
        .iter()
        .map(|point| RateSeriesPoint {
            time_s: point.time_s,
            qps: point.qps,
        })
        .collect::<Vec<_>>();
    validate_points(&points).with_context(|| format!("phase {index} rate_series"))
}

/// Wire-level fixed-schedule anchoring validation for one phase. The CLI flags
/// and the Config-v2 phase conversion reject `auto_offset` together with
/// `start_offset` at authoring time; this is the fail-closed backstop for
/// hand-authored protocol-v2 plans, matching the `rate_series`
/// checks above.
fn validate_fixed_schedule_offsets(index: usize, phase: &PhaseSpec) -> Result<()> {
    if let PhaseSpec::FixedSchedule {
        auto_offset,
        start_offset,
        ..
    } = phase
    {
        ensure!(
            !(*auto_offset && start_offset.is_some()),
            "phase {index} auto_offset cannot be true when start_offset is set"
        );
    }
    Ok(())
}

pub fn validate_plan(request: &NativeWorkloadPlan) -> Result<()> {
    let _content_server = request.sidecars.content_server()?;
    let gpu_telemetry = request.sidecars.gpu_telemetry()?;
    let network_latency = request.sidecars.network_latency()?;
    let server_metrics = request.sidecars.server_metrics()?;
    let live_streaming = request.sidecars.live_streaming()?;
    ensure!(
        !request.benchmark_id.trim().is_empty(),
        "benchmark_id cannot be empty"
    );
    ensure!(
        !request.models.items.is_empty(),
        "at least one model is required"
    );
    // A binding that never dials (dry_run fabricates every outcome from its
    // analytic model) accepts URL-less profiles; keyed on the resolved
    // transport binding — the same exemption the wire-level validators key on
    // the run's transport (`validate_endpoint_profiles_v2`,
    // `lower_server_metrics`), and the keyings must agree. A plan
    // carrying no resolved binding keeps the requirement (fail closed).
    ensure!(
        request
            .transport
            .as_ref()
            .is_some_and(|transport| !transport.requires_endpoint_urls())
            || !request.endpoint.default_urls()?.is_empty(),
        "at least one endpoint URL is required"
    );
    ensure!(!request.phases.is_empty(), "at least one phase is required");
    ensure!(request.workers > 0, "workers must be greater than zero");
    // Sketch retention keeps no per-record values, so per-record artifacts and the
    // native per-record OTLP histograms are impossible. The frontend already drops
    // these from the projection; this fail-closed check guards a hand-authored plan.
    if request.metrics.sketch {
        ensure!(
            request.artifacts.records_path.is_none()
                && request.artifacts.raw_path.is_none()
                && request.artifacts.outputs_path.is_none(),
            "sketch metrics mode cannot emit per-record artifacts \
             (records_path/raw_path/outputs_path); disable them or the sketch flag"
        );
    }
    ensure!(
        request
            .phases
            .iter()
            .any(|phase| !phase.common().exclude_from_results),
        "a profiling phase is required"
    );
    for (index, phase) in request.phases.iter().enumerate() {
        let common = phase.common();
        ensure!(
            common.exclude_from_results == common.is_warmup(),
            "phase {index} ({:?}) exclude_from_results disagrees with its semantic kind",
            common.name
        );
        validate_phase_rate_series(index, phase)?;
        validate_fixed_schedule_offsets(index, phase)?;
    }
    if gpu_telemetry.is_some() {
        require_single_profiling_phase(request, "GPU telemetry")?;
    }
    if network_latency.is_some() {
        require_single_profiling_phase(request, "network latency calibration")?;
    }
    if let Some(spec) = server_metrics {
        require_single_profiling_phase(request, "server metrics")?;
        // In-cluster pod discovery may supply the scrape targets, so an empty
        // URL list is valid while the run's discovery policy can contribute
        // endpoints; the capture side lowers no collector when it finds none.
        let discovery_may_supply_urls = spec.discovery.as_ref().is_some_and(|discovery| {
            discovery.mode
                != aiperf_core::protocol::protocol_dto::ServerMetricsDiscoveryMode::Disabled
        });
        ensure!(
            !spec.urls.is_empty() || discovery_may_supply_urls,
            "server metrics requires at least one endpoint URL"
        );
        ensure!(
            !spec.formats.is_empty(),
            "server metrics requires at least one export format"
        );
        let has_jsonl = spec
            .formats
            .contains(&aiperf_core::protocol::protocol_dto::ServerMetricsFormatSpec::Jsonl);
        let has_parquet = spec
            .formats
            .contains(&aiperf_core::protocol::protocol_dto::ServerMetricsFormatSpec::Parquet);
        ensure!(
            has_jsonl == spec.jsonl_path.is_some(),
            "server metrics jsonl_path must be present exactly when JSONL is selected"
        );
        ensure!(
            has_parquet == spec.parquet_wire_path.is_some(),
            "server metrics parquet_wire_path must be present exactly when Parquet is selected"
        );
    }
    if let Some(spec) = live_streaming {
        ensure!(
            spec.buffer_capacity > 0,
            "live streaming buffer_capacity must be positive"
        );
        ensure!(
            spec.otel.metrics_url.is_some(),
            "live streaming requires an OTel metrics destination"
        );
    }
    if let NativeDatasetPlan::StaticAccuracy(accuracy) = &request.dataset {
        accuracy.validate()?;
        for phase in &request.phases {
            ensure!(
                !matches!(
                    phase,
                    PhaseSpec::UserCentric { .. }
                        | PhaseSpec::FixedSchedule { .. }
                        | PhaseSpec::AgenticReplay { .. }
                ),
                "accuracy evaluator datasets are single-turn and require a concurrency or request-rate phase"
            );
        }
    }
    Ok(())
}

/// Whether the run requests a per-record artifact the fold path cannot yet stream,
/// which therefore disqualifies exact-fold.
///
/// The streaming [`RecordArtifactLane`] supports records JSONL, raw JSONL, CSV,
/// Parquet, and `outputs.json`. Per-record OTLP histograms fold into an
/// order-independent accumulator. `inputs.json` payloads are generated from
/// the resident dataset for eligible dataset types, so none of these outputs
/// requires record retention.
///
/// Parquet is unconditional (an ordinary dependency of every build), so the
/// Parquet sidecar always streams through the lane and never disqualifies
/// exact-fold.
pub fn wants_per_record_artifacts(
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
) -> bool {
    // Dataset-analysis (`--dry-run`) reads the full retained record set to derive its
    // per-turn / length / cache-reuse sections, so it disqualifies exact-fold on BOTH
    // the scheduled and graph paths (the graph path double-gates already — harmless).
    artifacts.dataset_analysis_path.is_some()
}

/// Generate the `inputs.json` sessions up front from the resident view.
/// The sequential source reads the already prepared resident dataset directly.
/// Returns the sessions ready for [`write_inputs_json`], or an error if the
/// source declines.
#[allow(clippy::too_many_arguments)]
pub fn build_up_front_input_sessions(
    view: &aiperf_workloads::dataset::ResidentDatasetView,
    source_factory: &dyn NativeConversationSourceFactory,
    primary_model: &str,
    default_output_tokens: usize,
    rng_root: RngRoot,
    tokenizer: Arc<dyn TextTokenizer>,
) -> Result<Vec<InputSession>> {
    let source = source_factory.build(
        view.clone(),
        primary_model.to_owned(),
        default_output_tokens,
        rng_root,
        tokenizer,
        true,
        // Authored templates consume neither a draw ordinal nor a marker mint.
        0,
        None,
    )?;
    let sessions = source
        .materialize_input_payloads()?
        .ok_or_else(|| anyhow!("resident dataset cannot generate inputs.json up front"))?;
    // Move the shared body handles through verbatim; each is validated once into
    // a borrowed RawValue at write time (`write_inputs_json`), not copied here.
    Ok(sessions
        .into_iter()
        .map(|session| InputSession {
            session_id: session.session_id,
            payloads: session.payloads,
        })
        .collect())
}

/// Name of the environment variable backing [`exact_fold_enabled_by_env`].
///
/// @env type: bool
/// @env default: const
/// @env description: Force-disable switch for the exact-fold retained-record optimization. The default is INVERTED from a typical env toggle: unset (or any value outside the falsy set, including a non-Unicode value) means exact-fold stays ENABLED. Setting it to `0`/`false`/`off`/`no` (case-insensitive, trimmed) disables exact-fold and retains full records instead.
const EXACT_FOLD_ENV: &str = "AIPERF_RUNTIME_EXACT_FOLD";
const DEFAULT_EXACT_FOLD_ENABLED: bool = true;

/// Force-disable switch for exact-fold. Default on;
/// `AIPERF_RUNTIME_EXACT_FOLD` set to `0`/`false`/`off`/`no` retains records.
pub fn exact_fold_enabled_by_env() -> bool {
    match aiperf_core::env::read_raw(EXACT_FOLD_ENV) {
        Ok(Some(value)) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Ok(None) | Err(_) => DEFAULT_EXACT_FOLD_ENABLED,
    }
}

// Exact-fold is eligible when no downstream consumer requires retained records.
// Sharded and distributed execution merge worker-local exact stores independently.
pub fn exact_fold_eligible(inputs: ExactFoldInputs) -> bool {
    // If any attached consumer needs the full retained record, exact-fold is
    // disqualified.
    let live_demand_retains = inputs
        .live_demand
        .is_some_and(|d| d.contains(crate::capture::execute::live_fanout::Demand::RETAINED));
    !inputs.sketch_mode
        && !inputs.has_accuracy
        && !inputs.wants_adaptive_record
        && !live_demand_retains
        && !inputs.wants_per_record_artifacts
}

// Inputs considered by exact-fold eligibility.
#[derive(Clone, Copy, Debug)]
pub struct ExactFoldInputs {
    /// Sketch storage mode: has its own bounded t-digest fold path.
    pub sketch_mode: bool,
    /// Recorded for call-site clarity; does not affect eligibility.
    pub shardable: bool,
    /// Recorded for call-site clarity; does not affect eligibility.
    pub is_distributed: bool,
    /// A static/stateful accuracy run: retains records for post-run scoring.
    pub has_accuracy: bool,
    /// Adaptive scale: samples retained per-turn records per control window.
    pub wants_adaptive_record: bool,
    /// The union of live consumers' demand: if any consumer requires a retained
    /// record, exact-fold is disqualified.
    pub live_demand: Option<crate::capture::execute::live_fanout::Demand>,
    /// An artifact that cannot stream through the lane — dataset analysis, which
    /// reads the full retained record set ([`wants_per_record_artifacts`]).
    pub wants_per_record_artifacts: bool,
}

#[cfg(test)]
mod tests;

/// Resolve the endpoint binding for a scheduled dataset source.
///
/// A resident binding is the exact immutable table/default pair used during
/// scheduled lowering. It must win over the worker-local factory everywhere a
/// source is built; the factory remains the fallback for datasets that were
/// not resident-lowered and for worker-local transport materialization.
pub fn resident_dataset_source_resolver(
    binding: Option<&ResidentDatasetEndpointBinding>,
    table_factory: &aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory,
) -> Result<std::rc::Rc<dyn aiperf_workloads::multiturn::PreparedTurnEndpointResolver>> {
    match binding {
        Some(binding) => binding.resolver(),
        None => table_factory.coordinator_resolver(),
    }
}
