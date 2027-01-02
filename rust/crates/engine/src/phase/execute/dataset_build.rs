// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset, config, distribution, and phase-plan builders for native runs.

use aiperf_core::rng::RuntimeRngBackend;
use aiperf_core::rng::configured_runtime_rng_backend;
#[cfg(feature = "distributed")]
use anyhow::Context;

#[cfg(test)]
use crate::phase::execute::plan::native_scheduled_resources;
use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::protocol::protocol_dto::{AdaptiveControlVariableSpec, AdaptiveScaleSpec};
use aiperf_core::rng::RngRoot;
use aiperf_workloads::adaptive::make_interval_generator;
#[cfg(test)]
use aiperf_workloads::input::dataset_builders::build_file_dataset;
use aiperf_workloads::scheduled_phase::policy::{ancillary_policies, credit_phase, phase_config};

use anyhow::bail;
use anyhow::{Result, anyhow, ensure};
use std::cell::RefCell;
use std::{
    path::{Component, Path, PathBuf},
    rc::Rc,
    sync::Arc,
};
use {
    crate::phase::execute::plan::NativeScheduledResources,
    aiperf_workloads::adaptive::AdaptiveTerminalRecordSource,
    aiperf_workloads::phase_decision::ramp::integer_adaptive_bound,
    aiperf_workloads::phase_decision::ramp::ramp_controller,
    aiperf_workloads::scheduled_phase::ScheduledPhaseResources,
    aiperf_workloads::scheduled_phase::SlotPoolPhaseResources,
    aiperf_workloads::scheduled_phase::adaptive::adaptive_runtime_extension,
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
};
use {
    aiperf_core::model::metrics::CATALOG, aiperf_core::model::metrics::MetricsConfig,
    aiperf_core::model::metrics::SloThreshold,
};
use {
    aiperf_core::protocol::protocol_dto::MetricsSpec,
    aiperf_core::protocol::protocol_dto::PhaseSpec,
};
use {aiperf_workloads::adaptive::SlotPool, aiperf_workloads::adaptive::UserTarget};
use {
    aiperf_workloads::multiturn::ConversationSource,
    aiperf_workloads::multiturn::NativeDatasetConversationSource,
    aiperf_workloads::multiturn::PreparedTurnEndpointResolver,
    aiperf_workloads::multiturn::RunScopedSampler,
};
use {
    aiperf_workloads::scheduling::fixed_schedule::DatasetFixedScheduleSource,
    aiperf_workloads::scheduling::fixed_schedule::FixedScheduleConfig,
    aiperf_workloads::scheduling::fixed_schedule::FixedScheduleWorkload,
    aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar,
    aiperf_workloads::scheduling::request_rate::RequestRateWorkload,
    aiperf_workloads::scheduling::scheduled::Workload,
    aiperf_workloads::scheduling::user_centric::UserCentricConfig,
    aiperf_workloads::scheduling::user_centric::UserCentricWorkload,
};
use {
    aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseKind,
    aiperf_workloads::timing::StopConfig,
};

// Python sampler namespaces are derived from the global run root, not a phase.
pub fn scheduled_dataset_sampler_root(
    dataset_root: RngRoot,
    run_root: RngRoot,
    phase_index: usize,
    backend: RuntimeRngBackend,
) -> RngRoot {
    match backend {
        RuntimeRngBackend::Python => run_root,
        RuntimeRngBackend::Rust => {
            dataset_root.derive_root(&format!("runner.phase.{phase_index}.dataset"))
        }
    }
}

/// Tree lineage rides EVERY agentic replay phase, warmup included: an ordinary
/// snapshot-primer warmup dispatches through the same realized instance graph
/// as profiling — the primer bypasses the join gates at runtime, never its
/// lineage. Erasing tree facts for a non-pressure warmup would break the
/// cross-phase handoff of the realized UUID graph.
fn agentic_phase_tree_specs(
    trees: &[aiperf_workloads::scheduling::agentic_tree::TreeSpec],
) -> Rc<Vec<aiperf_workloads::scheduling::agentic_tree::TreeSpec>> {
    Rc::new(trees.to_vec())
}

pub fn dataset_default_output_tokens(
    view: &aiperf_workloads::dataset::ResidentDatasetView,
) -> Result<usize> {
    view.default_output_tokens()
        .map_err(|error| anyhow!("accuracy evaluator dataset has no output-token limit: {error}"))
}

/// Prepared conversation-source construction behind the shared scheduled workload.
/// Both protocol endpoint bindings implement this seam without branching inside
/// phase or scheduler policy.
pub trait NativeConversationSourceFactory {
    /// `phase_draw_base` is the run-global count of draws prior phases issued
    /// (the phase's draw base, e.g. `compute_phase_draw_bases`): the frontier
    /// this phase's run-scoped cache-bust markers continue from.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        view: aiperf_workloads::dataset::ResidentDatasetView,
        model: String,
        default_output_tokens: usize,
        rng_root: RngRoot,
        tokenizer: Arc<dyn TextTokenizer>,
        sequential: bool,
        phase_draw_base: u64,
        cache_bust: Option<(
            &str,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget,
        )>,
    ) -> Result<Box<dyn ConversationSource>>;
}

pub struct PreparedNativeConversationSourceFactory<'a> {
    pub endpoint_resolver: Rc<dyn PreparedTurnEndpointResolver>,
    pub samplers: &'a aiperf_workloads::dataset::SamplerRegistry,
    /// Transport-selected request materialization target.
    pub materializer: Arc<dyn aiperf_workloads::dataset::RequestMaterializer>,
    /// This transport requires its worker-local session to construct the
    /// endpoint-owned gRPC operation.
    pub defer_grpc_operations: bool,
    /// Suppress relative delays without changing resident or cached dataset metadata.
    pub ignore_trace_delays: bool,
    /// End a multi-turn conversation when one of its turns is truncated at the
    /// output-token cap.
    pub end_conversation_on_truncation: bool,
    /// Suffix media UUIDs with the trajectory's RID digest on dispatch.
    pub cache_bust_media_uuids: bool,
    /// The dataset instance partition this source draws. `None` reads the
    /// process-global partition; thread-per-core execution injects a per-thread
    /// partition that `AIPERF_WORKER_GROUP_ID`/`_COUNT` cannot express.
    pub worker_group_partition: Option<ModuloWorkerGroupPartition>,
    /// Draw absolute positions over the **whole** corpus, ignoring every
    /// residue filter including the one this process would otherwise inherit
    /// from `AIPERF_WORKER_GROUP_*`.
    ///
    /// Controller-owned routing only. The controller names absolute
    /// conversation indices, so a source filtered to a residue class here could
    /// not honour the ones outside it; this overrides the filter itself.
    pub whole_corpus_positions: bool,
    /// The run's one dataset sampler, built on the first phase and reused by
    /// every later phase. The factory is constructed once per run (per thread
    /// under thread-per-core), so its lifetime is exactly the sharing scope
    /// Python gets from building the sampler in `PhaseOrchestrator.__init__`.
    pub run_sampler: RunScopedSampler,
}

impl NativeConversationSourceFactory for PreparedNativeConversationSourceFactory<'_> {
    fn build(
        &self,
        view: aiperf_workloads::dataset::ResidentDatasetView,
        model: String,
        default_output_tokens: usize,
        rng_root: RngRoot,
        tokenizer: Arc<dyn TextTokenizer>,
        sequential: bool,
        phase_draw_base: u64,
        cache_bust: Option<(
            &str,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget,
        )>,
    ) -> Result<Box<dyn ConversationSource>> {
        let source = if self.whole_corpus_positions {
            ensure!(
                !sequential,
                "controller-owned routing cannot drive an authored fixed schedule: the \
                 controller owns arrival timing"
            );
            // The materializer/tokenizer this constructor installs are replaced
            // by the `with_*` overrides below, exactly as the other two arms'
            // are.
            NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
                view,
                model,
                default_output_tokens,
                self.endpoint_resolver.clone(),
                Some(&self.run_sampler),
            )?
        } else if sequential {
            NativeDatasetConversationSource::sequential_with_prepared_resolver_for_partition(
                view,
                model,
                default_output_tokens,
                self.endpoint_resolver.clone(),
                self.worker_group_partition,
            )?
        } else {
            NativeDatasetConversationSource::preferred_with_prepared_resolver_for_partition(
                view,
                model,
                default_output_tokens,
                rng_root,
                self.samplers,
                self.endpoint_resolver.clone(),
                self.worker_group_partition,
                Some(&self.run_sampler),
            )?
        };
        let source = match cache_bust {
            Some((benchmark_id, target)) if !self.whole_corpus_positions => source
                .with_cache_bust_markers(
                    self.run_sampler
                        .cache_bust_markers(
                            benchmark_id,
                            target,
                            self.worker_group_partition
                                .or_else(ModuloWorkerGroupPartition::from_env),
                        )?
                        .for_phase(phase_draw_base),
                ),
            _ => source,
        };
        Ok(Box::new(
            source
                .with_request_materializer(self.materializer.clone())
                .with_response_tokenizer(tokenizer)
                .with_deferred_turn_bodies(self.defer_grpc_operations)
                .with_ignore_trace_delays(self.ignore_trace_delays)
                .with_end_conversation_on_truncation(self.end_conversation_on_truncation)
                .with_cache_bust_media_uuids(self.cache_bust_media_uuids),
        ))
    }
}

/// This phase's residue in the run's user-centric phase axis: its ordinal
/// among the executed user-centric phases and their total. The executed phase
/// list is identical on every shard and worker group (thread slicing changes
/// budgets, never the variant sequence), so every shard derives the same
/// scope without coordination. Non-user-centric phases mint globally unique
/// session ids without a scope (random UUIDs, or corpus-owned
/// `fixed-schedule-<conversation_id>`) and get the identity scope, which the
/// user-centric arm never sees.
#[expect(
    clippy::expect_used,
    reason = "invariant: the ordinal counts user-centric phases strictly before this one, so it is below the total"
)]
pub fn user_centric_phase_scope(
    phases: &[PhaseSpec],
    phase_index: usize,
) -> aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope {
    let is_user_centric = |phase: &PhaseSpec| matches!(phase, PhaseSpec::UserCentric { .. });
    if !phases.get(phase_index).is_some_and(is_user_centric) {
        return aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single();
    }
    let ordinal = phases[..phase_index]
        .iter()
        .filter(|phase| is_user_centric(phase))
        .count() as u32;
    let count = phases.iter().filter(|phase| is_user_centric(phase)).count() as u32;
    aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::new(ordinal, count)
        .expect("ordinal is built below count")
}

/// Lower one authored phase into the shared scheduled runtime above the
/// injected `{transport, clock}` seams.
///
/// Dataset filtering/materialization, arrival policy, session/prefill
/// admission, fixed/user-centric scheduling, ramps, cancellation, adaptive
/// control, and phase lifecycle are deliberately composed here once. Backend
/// adapters may decorate the returned plan with observers or sidecars, but do
/// not reproduce its scheduler logic.
#[allow(clippy::too_many_arguments)]
pub fn build_native_scheduled_phase_plan_with_source_factory(
    phase_index: usize,
    profiling_index: Option<usize>,
    // Original authored position of this phase from the lowering's origin map
    // (`None` for a lowering-synthesized phase). Stamped onto the phase config
    // before `ScheduledPhasePlan` creation; never inferred downstream.
    authored_phase_index: Option<usize>,
    phase: &PhaseSpec,
    seamless_to_next: bool,
    view: &aiperf_workloads::dataset::ResidentDatasetView,
    primary_model: &str,
    default_output_tokens: usize,
    dataset_rng_root: RngRoot,
    rng_root: RngRoot,
    // Cancellation derives from its own root, never from `rng_root`: the
    // single-issuer paths (single-thread, centralized, offline) pass the run
    // root for both (the oracle's global-root stream), while thread-per-core
    // `independent` sharding passes the per-shard split under
    // `timing.request.cancellation.worker`
    // (`execute::sharding::scheduled_shard_rng_roots`). Arrival intervals
    // derive the oracle's `timing.request.{poisson,gamma}_interval` stream from
    // `rng_root` itself, so an authored `random_seed` reproduces one identical
    // arrival process in every phase, on every thread, and in every execution
    // mode.
    cancellation_rng_root: RngRoot,
    source_factory: &dyn NativeConversationSourceFactory,
    tokenizer: Arc<dyn TextTokenizer>,
    clock: Rc<dyn Clock>,
    start_ns: i64,
    benchmark_id: &str,
    artifact_dir: &Path,
    endpoint_names: &[String],
    shared: &NativeScheduledResources,
    adaptive_record_source: Option<Rc<dyn AdaptiveTerminalRecordSource>>,
    on_failure: OnFailure,
    // Static marker placement resolved by the owning dataset adapter, never
    // guessed from composed message bytes or identities.
    agentic_cache_bust_target: Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    scheduled_cache_bust_target: Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    // Side-channel subagent join-gate specs (empty for every non-agentic run).
    // Consumed only by the `agentic_replay` phase branch below.
    agentic_trees: std::sync::Arc<Vec<aiperf_workloads::scheduling::agentic_tree::TreeSpec>>,
    // Concurrency-lane plan for agentic replay (empty otherwise).
    agentic_lanes: std::sync::Arc<aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan>,
    // Cross-phase accelerated cache-warmup handoff carrier (empty for every
    // non-accelerated run). Consumed only by the `agentic_replay` phase branch.
    warmup_handoff: aiperf_workloads::scheduling::agentic_tree::WarmupHandoffCarrierAny,
    // Whether this phase routes single-turn credits whose body the WORKER
    // builds (`--dispatch centralized`); see
    // `RequestRateWorkload::with_deferred_single_turn_bodies`.
    defer_single_turn_bodies: bool,
    // The run-global count of draws prior phases issued — the frontier this
    // phase's cache-bust markers continue from, not a per-phase restart.
    phase_draw_base: u64,
    // The authored user-centric cohort and this shard's place in it, for a
    // thread-sliced `user_centric` phase. `None` for every other phase shape and
    // for the un-sliced single-issuer paths, where the shard-local plan already
    // is the authored one.
    authored_user_centric: Option<
        &aiperf_workloads::scheduling::user_centric::AuthoredUserCentricCohort,
    >,
    // This shard's residue in the run's `(worker_group × thread)` grid. Only
    // the `user_centric` arm consumes it: each shard's `UserCentricWorkload`
    // strides its session correlation ids by it so the exported
    // `metadata.x_correlation_id` stays unique across worker threads (the
    // identity `(0, 1)` partition keeps the single-issuer oracle sequence).
    // Other phase shapes mint globally unique session ids without a scope
    // (random UUIDs, or corpus-owned `fixed-schedule-<conversation_id>`).
    user_id_scope: ModuloWorkerGroupPartition,
    // This phase's residue in the run's user-centric phase axis (see
    // [`user_centric_phase_scope`]). Only the `user_centric` arm consumes it:
    // each phase's `UserCentricWorkload` strides its session correlation ids
    // by it so the exported `metadata.x_correlation_id` stays unique across
    // the run's user-centric phases (the identity scope keeps a single-phase
    // run's oracle sequence byte-identical).
    user_phase_scope: aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope,
) -> Result<ScheduledPhasePlan> {
    ensure!(
        agentic_cache_bust_target.is_none() || scheduled_cache_bust_target.is_none(),
        "ordinary scheduled cache-bust policy cannot claim AgentX reset semantics"
    );
    // Agentic replay consumes both fields during normal phase construction below.
    let _ = &agentic_trees;
    let _ = &warmup_handoff;
    let phase_rng = scheduled_dataset_sampler_root(
        dataset_rng_root,
        rng_root,
        phase_index,
        configured_runtime_rng_backend(),
    );
    let phase_dataset = match phase {
        PhaseSpec::FixedSchedule {
            start_offset,
            end_offset,
            ..
        } => view.filter_first_turn_window(*start_offset, *end_offset)?,
        _ => view.clone(),
    };
    let mut source = source_factory.build(
        phase_dataset,
        primary_model.to_owned(),
        default_output_tokens,
        phase_rng,
        tokenizer,
        matches!(phase, PhaseSpec::FixedSchedule { .. }),
        phase_draw_base,
        if matches!(phase, PhaseSpec::AgenticReplay { .. }) {
            None
        } else {
            scheduled_cache_bust_target.map(|target| (benchmark_id, target))
        },
    )?;
    // The coordinator already resolved and recorded the effective run root.
    // Identity never draws entropy or borrows the dataset sampler's phase seed.
    let identity_scope = aiperf_core::dispatch::identity::IdentityScope {
        seed: rng_root.seed().unwrap_or(0),
        phase: format!("phase:{phase_index}"),
        lane: source.identity_lane(),
        mint: shared.identity_mint.clone(),
    };
    let basis = source.configure_identity(
        identity_scope.seed,
        &identity_scope.phase,
        identity_scope.mint.clone(),
    )?;
    ensure!(
        basis == aiperf_workloads::multiturn::IdentityBasis::RunWide,
        "scheduled source refused run-wide identity custody"
    );
    let marker_phase = source.cache_bust_phase();
    // Capture this source's window-filtered, shard-owned dimensions before
    // moving it into the workload. A request cap may shorten its replay.
    let fixed_schedule_trace_dimensions =
        matches!(phase, PhaseSpec::FixedSchedule { .. }).then(|| {
            let mut sessions = 0_u64;
            let mut turns = 0_u64;
            for conversation in source.conversations() {
                sessions += 1;
                turns += conversation.turns.len() as u64;
            }
            (turns, sessions)
        });
    let full_pass = phase.common().sessions_from_dataset
        || phase.common().sessions.is_some_and(PhaseSessions::is_all);
    let full_pass_sessions = if full_pass {
        ensure!(
            aiperf_workloads::dataset::sampler::supports_full_pass_sampling(
                view.sampling_strategy()
            ),
            "Phase '{}' sets sessions: all (one full pass over every conversation), but sampling \
             strategy {:?} cannot guarantee coverage. Random sampling and custom strategies can \
             repeat some conversations and skip others. Use --dataset-sampling-strategy \
             sequential or shuffle, or bound the run with --num-conversations (sessions: N in YAML).",
            phase.common().name,
            view.sampling_strategy()
        );
        let unresolved = phase.common().sessions.is_some_and(PhaseSessions::is_all);
        unresolved.then(|| view.sampleable_positions().count() as u64)
    } else {
        None
    };
    let (
        mut workload,
        intervals,
        phase_session,
        phase_prefill,
        enforce_stop,
        resources,
        user_target,
        additional_observers,
    ): PhaseRuntimeParts = match phase {
        PhaseSpec::Concurrency { .. }
        | PhaseSpec::Poisson { .. }
        | PhaseSpec::NeymanScott { .. }
        | PhaseSpec::BartlettLewis { .. }
        | PhaseSpec::Cox { .. }
        | PhaseSpec::Gamma { .. }
        | PhaseSpec::Constant { .. } => {
            #[expect(
                clippy::expect_used,
                reason = "invariant: every request-rate phase variant matched here has an arrival policy"
            )]
            let (arrival, rate, smoothness) = phase
                .request_arrival()
                .expect("request-rate phase variants have an arrival policy");
            let intervals = Rc::new(RefCell::new(make_interval_generator(
                arrival, rate, smoothness, rng_root,
            )?));
            let (session, prefill) = paced_phase_pools(phase, shared);
            let workload = Rc::new(
                RequestRateWorkload::with_components(
                    source,
                    intervals.clone(),
                    session.clone(),
                    prefill.clone(),
                )?
                .with_failure_policy(on_failure)
                .with_connect_backoff_notice(shared.connect_backoff_notice.clone())
                // Under `independent` dispatch this phase was rate-sliced per
                // thread; the stagger interleaves the `W` sliced streams on
                // the single-issuer grid instead of firing in coincident
                // batches. `0` under every other mode / single-thread.
                .with_arrival_stagger_ns(shared.rate_stagger_ns)
                .with_independent_peers(shared.has_independent_peers)
                .with_deferred_single_turn_bodies(defer_single_turn_bodies),
            ) as Rc<dyn Workload>;
            (
                workload,
                intervals,
                session,
                prefill,
                true,
                shared.phase.clone(),
                None,
                Vec::new(),
            )
        }
        PhaseSpec::UserCentric {
            rate,
            users,
            concurrency,
            ..
        } => {
            // The ramp controller below receives the same prefill pool as the
            // workload, so its limits apply to first turns and continuations.
            ensure!(
                phase.common().rate_ramp.is_none(),
                "user_centric cadence is authored and does not accept rate_ramp"
            );
            let adaptive = phase.common().adaptive_scale.as_ref();
            let initial_users = adaptive
                .filter(|adaptive| {
                    matches!(
                        adaptive.control_variable,
                        AdaptiveControlVariableSpec::Users
                    )
                })
                .map(|adaptive| {
                    adaptive
                        .minimum_as_f64()
                        .map_err(|error| anyhow!(error))
                        .and_then(|minimum| integer_adaptive_bound(minimum, "users minimum"))
                })
                .transpose()?
                .unwrap_or(*users);
            let session_concurrency = match (adaptive, concurrency) {
                (
                    Some(
                        adaptive @ AdaptiveScaleSpec {
                            control_variable: AdaptiveControlVariableSpec::Concurrency,
                            ..
                        },
                    ),
                    None,
                ) => Some(integer_adaptive_bound(
                    adaptive.maximum_as_f64().map_err(|error| anyhow!(error))?,
                    "concurrency maximum",
                )?),
                _ => *concurrency,
            };
            // The phase-resolved pool wins when one exists: the per-thread
            // run-wide pool a preceding rate phase's seamless handoff may still
            // hold debt on.
            // Otherwise the cap is private to this phase and built at the
            // authored (already thread-sliced) limit.
            let phase_prefill = phase.common().prefill_concurrency.map(|limit| {
                shared
                    .prefill
                    .clone()
                    .unwrap_or_else(|| Rc::new(SlotPool::new(limit)))
            });
            let concrete = Rc::new(UserCentricWorkload::with_prefill_slots(
                UserCentricConfig {
                    num_users: initial_users,
                    request_rate: *rate,
                    concurrency: session_concurrency,
                    prefill_concurrency: phase.common().prefill_concurrency,
                },
                source,
                phase_prefill.clone(),
                credit_phase(phase),
                authored_user_centric.copied(),
                // This shard's user-id residue: session correlation ids stay
                // run-global when thread-per-core sharding builds one workload
                // per worker thread.
                user_id_scope,
                // This phase's user-id residue: session correlation ids stay
                // run-global when more than one user-centric phase executes —
                // each phase otherwise restarts the same dense local sequence.
                user_phase_scope,
            )?);
            let phase_session = concrete.session_slots();
            let user_target: Rc<dyn UserTarget> = Rc::new(concrete.control());
            let resources: Rc<dyn ScheduledPhaseResources> = Rc::new(SlotPoolPhaseResources::new(
                phase_session.clone(),
                phase_prefill.clone(),
            ));
            let intervals = Rc::new(RefCell::new(make_interval_generator(
                aiperf_core::protocol::protocol_dto::ArrivalPattern::ConcurrencyBurst,
                None,
                None,
                rng_root,
            )?));
            (
                concrete,
                intervals,
                phase_session,
                phase_prefill,
                true,
                resources,
                Some(user_target),
                Vec::new(),
            )
        }
        PhaseSpec::FixedSchedule {
            auto_offset,
            start_offset,
            ..
        } => {
            ensure!(
                phase.common().concurrency_ramp.is_none()
                    && phase.common().prefill_ramp.is_none()
                    && phase.common().rate_ramp.is_none(),
                "fixed_schedule phases have authored timestamps and do not accept ramps"
            );
            let schedule_source = Rc::new(DatasetFixedScheduleSource::new(FixedScheduleConfig {
                auto_offset_timestamps: *auto_offset,
                start_offset_ms: *start_offset,
            })?);
            // The trace owns arrival timing; the phase's own session and
            // prefill caps still admit its turns, as the oracle's issuer does.
            // A cap this phase does not author leaves its turns unadmitted.
            let session_slots = phase.concurrency().and_then(|_| shared.session.clone());
            let prefill_slots = phase
                .common()
                .prefill_concurrency
                .and_then(|_| shared.prefill.clone());
            let workload = Rc::new(
                FixedScheduleWorkload::new(source, schedule_source, credit_phase(phase))?
                    .with_origin(shared.fixed_schedule_origin.clone())
                    .with_admission(session_slots.clone(), prefill_slots.clone()),
            ) as Rc<dyn Workload>;
            let intervals = Rc::new(RefCell::new(make_interval_generator(
                aiperf_core::protocol::protocol_dto::ArrivalPattern::ConcurrencyBurst,
                None,
                None,
                rng_root,
            )?));
            (
                workload,
                intervals,
                session_slots,
                prefill_slots,
                false,
                shared.phase.clone(),
                None,
                Vec::new(),
            )
        }
        PhaseSpec::AgenticReplay {
            idle_gap_cap_seconds,
            system_idle_gap_cap_seconds,
            burst_phase_starts,
            concurrency,
            ..
        } => {
            ensure!(
                phase.common().concurrency_ramp.is_none()
                    && phase.common().prefill_ramp.is_none()
                    && phase.common().rate_ramp.is_none(),
                "agentic_replay phases own their dispatch timing and do not accept ramps"
            );
            {
                use {
                    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
                    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
                    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
                };
                let agentic_phase =
                    aiperf_workloads::phase_decision::agentic_replay::agentic_phase_role(phase);
                let config = AgenticReplayConfig {
                    phase: agentic_phase,
                    system_idle_gap_cap_ms: system_idle_gap_cap_seconds.map(|s| s * 1000.0),
                    burst_phase_starts: *burst_phase_starts,
                    benchmark_id: benchmark_id.to_string(),
                    cache_bust_target: agentic_cache_bust_target.ok_or_else(|| {
                        anyhow!("scheduled agentic prepared-input archive is missing agentic_cache_bust_target; regenerate with `aiperf cache create -f CONFIG -o ARCHIVE` before replay")
                    })?,
                    // Every agentic phase carries the same lineage. The join
                    // gate is bypassed only for mandatory primer turns; a
                    // pressure warmup's additional turns still honor causal
                    // joins, and profiling always gates.
                    trees: agentic_phase_tree_specs(agentic_trees.as_ref()),
                    concurrency: *concurrency,
                    lanes: agentic_lanes.clone(),
                    // Accelerated cache-warmup is a WARMUP-phase concern; the
                    // authored `agentic_cache_warmup_duration` is threaded onto
                    // the warmup phase's common by `lower_legacy_agentic`. The
                    // PROFILING instance never drives the substage.
                    cache_warmup_duration_s: match agentic_phase {
                        AgenticPhase::Warmup => phase.common().agentic_cache_warmup_duration,
                        AgenticPhase::Profiling => None,
                    },
                    warmup_requests_per_lane: match agentic_phase {
                        AgenticPhase::Warmup => phase.common().warmup_requests_per_lane,
                        AgenticPhase::Profiling => None,
                    },
                    // Force `max_tokens=1` on the WARMUP instance when accelerated
                    // cache-warmup is armed (Python `_WARMUP_MAX_TOKENS=1`); the
                    // PROFILING instance and non-accelerated warmup keep recorded caps.
                    max_tokens_override: aiperf_workloads::phase_decision::agentic_replay::agentic_max_tokens_override(phase),
                    // Shared cross-phase handoff carrier: both agentic instances
                    // downcast the SAME run-scoped carrier so WARMUP's finalize is
                    // visible to PROFILING's resume. The lowerer creates the typed
                    // carrier unconditionally for every agentic run, so a failed
                    // downcast here is a lowering bug — fail closed rather than
                    // minting an independent per-phase carrier.
                    warmup_handoff: aiperf_workloads::phase_decision::agentic_replay::downcast_warmup_handoff_carrier(
                        &warmup_handoff,
                    )
                    .ok_or_else(|| {
                        anyhow!(
                            "agentic_replay phase requires the typed run-scoped warmup handoff carrier"
                        )
                    })?,
                    // Trace caps are profiling-only runtime watchdogs. Warmup
                    // lead capping applies the system idle cap at dispatch
                    // (scheduler-owned), never at dataset build.
                    root_idle_gap_cap_seconds: *idle_gap_cap_seconds,
                };
                let concrete = Rc::new(AgenticReplayWorkload::new(source, config)?);
                let additional_observers = Vec::new();
                let workload = concrete as Rc<dyn Workload>;
                let intervals = Rc::new(RefCell::new(make_interval_generator(
                    aiperf_core::protocol::protocol_dto::ArrivalPattern::ConcurrencyBurst,
                    None,
                    None,
                    rng_root,
                )?));
                (
                    workload,
                    intervals,
                    None,
                    None,
                    // enforce_stop=false: the agentic mode owns its dispatch timing
                    // (no rate/concurrency gate). The phase runtime still enforces
                    // the duration budget and cancels pending recycles at expiry;
                    // recycle re-draws until then to sustain the run.
                    false,
                    Rc::new(aiperf_workloads::scheduled_phase::NoopScheduledPhaseResources),
                    None,
                    additional_observers,
                )
            }
        }
        // `source_paced` is graph-only: the scheduled workload has no graph
        // source to supply the pace, and config validation refuses it for every
        // non-source graph dataset before this runs
        // (`validate_source_paced`). Fail closed here
        // as the hand-authored-plan backstop rather than silently pacing.
        PhaseSpec::SourcePaced { .. } => bail!(
            "source_paced phase {:?} is graph-only and has no scheduled workload; \
             the graph source supplies its own pacing",
            phase.common().name
        ),
    };
    if full_pass {
        let Some(workload) = Rc::get_mut(&mut workload) else {
            bail!("full-pass workload is shared before sampler setup");
        };
        workload.set_full_pass(phase_draw_base);
    }
    let policies = ancillary_policies(phase, endpoint_names, cancellation_rng_root)?;
    let controller = ramp_controller(
        phase,
        clock,
        intervals.clone(),
        phase_session.clone(),
        phase_prefill.clone(),
        rng_root,
    )?;
    let runtime_extension = adaptive_runtime_extension(
        phase,
        benchmark_id,
        artifact_dir,
        Some(phase_index),
        profiling_index,
        shared.run_utc_anchor,
        intervals,
        phase_session,
        phase_prefill,
        user_target,
        adaptive_record_source,
        shared.adaptive_live.clone().map(|live| {
            std::rc::Rc::new(
                move |config: &aiperf_workloads::adaptive::AdaptiveRunConfig| live.windows(config),
            ) as aiperf_workloads::scheduled_phase::adaptive::AdaptiveLiveWindowsFactory
        }),
    )?;
    let mut config =
        phase_config(phase, seamless_to_next)?.with_authored_phase_index(authored_phase_index);
    if let Some((turns, sessions)) = fixed_schedule_trace_dimensions {
        config.stop.total_expected_requests = Some(
            config
                .stop
                .total_expected_requests
                .map_or(turns, |cap| cap.min(turns)),
        );
        config.stop.expected_num_sessions = Some(sessions);
    } else if let Some(sessions) = full_pass_sessions {
        config.stop.expected_num_sessions = Some(sessions);
    }
    let workload: Rc<dyn Workload> = if scheduled_cache_bust_target.is_some() {
        Rc::new(
            aiperf_workloads::scheduling::marker_frontier::MarkerScopedWorkload::new(
                workload,
                marker_phase,
                shared.marker_frontiers.clone(),
                phase_index,
                shared.marker_participant,
            ),
        )
    } else {
        workload
    };
    let capture_ledger = crate::kernel::capture_ledger::scoped_producer().map(|producer| {
        Rc::new(producer) as Rc<dyn aiperf_workloads::scheduling::ledger_facts::LedgerSink>
    });
    let mut plan = ScheduledPhasePlan::new(config, workload, policies)
        .with_capture_ledger(capture_ledger)
        .with_identity_scope(identity_scope)
        .with_enforce_stop(enforce_stop)
        .with_start_ns(start_ns)
        .with_resources(resources)
        .with_controller(controller)
        .with_additional_observers(additional_observers);
    if let Some(extension) = runtime_extension {
        plan = plan.with_runtime_extension(extension);
    }
    Ok(plan)
}

/// Lower one authored phase of a `WorkloadKind::Agent` run onto the shared
/// scheduled runtime: the phase admits live agent sessions
/// ([`crate::phase::agent::AgentWorkload`]) instead of dataset turns.
///
/// A `concurrency` phase is `N` live sessions over the phase's long-lived
/// session pool; a rate phase reads its arrival policy as the session-arrival
/// rate, paced by the same stagger (`independent`) the request-rate workload
/// uses. Ramps act on the same
/// interval generator and pool. Phase shapes an agent run cannot honor are
/// refused here as well as at validation (defense in depth for run
/// constructions that bypass static validation).
#[allow(clippy::too_many_arguments)]
pub fn build_agent_phase_plan(
    phase_index: usize,
    // Original authored position of this phase; see
    // [`build_native_scheduled_phase_plan_with_source_factory`].
    authored_phase_index: Option<usize>,
    phase: &PhaseSpec,
    seamless_to_next: bool,
    rng_root: RngRoot,
    cancellation_rng_root: RngRoot,
    clock: Rc<dyn Clock>,
    start_ns: i64,
    endpoint_names: &[String],
    shared: &NativeScheduledResources,
    services: &Rc<crate::phase::agent::workload::AgentWorkerServices>,
    credit_source: Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>,
) -> Result<ScheduledPhasePlan> {
    let (arrival, rate, smoothness) = match phase {
        PhaseSpec::Concurrency { .. }
        | PhaseSpec::Poisson { .. }
        | PhaseSpec::NeymanScott { .. }
        | PhaseSpec::BartlettLewis { .. }
        | PhaseSpec::Cox { .. }
        | PhaseSpec::Gamma { .. }
        | PhaseSpec::Constant { .. } => phase
            .request_arrival()
            .ok_or_else(|| anyhow!("agent rate phases carry an arrival policy"))?,
        PhaseSpec::UserCentric { .. }
        | PhaseSpec::FixedSchedule { .. }
        | PhaseSpec::SourcePaced { .. }
        | PhaseSpec::AgenticReplay { .. } => bail!(
            "agent phases are concurrency or rate phases; {:?} is refused",
            phase.common().name
        ),
    };
    let common = phase.common();
    ensure!(
        !common.is_warmup(),
        "agent phases refuse the warmup role (phase {:?})",
        common.name
    );
    ensure!(
        common.prefill_concurrency.is_none() && common.prefill_ramp.is_none(),
        "agent phases refuse prefill admission (phase {:?})",
        common.name
    );
    ensure!(
        common.adaptive_scale.is_none(),
        "agent phases refuse adaptive_scale (phase {:?})",
        common.name
    );
    ensure!(
        common.cancellation.is_none(),
        "agent phases refuse cancellation (phase {:?})",
        common.name
    );
    let identity_scope = aiperf_core::dispatch::identity::IdentityScope {
        seed: rng_root.seed().unwrap_or(0),
        phase: format!("phase:{phase_index}"),
        lane: services.identity_lane()?,
        mint: shared.identity_mint.clone(),
    };
    services.warn_on_truncating_request_slice(phase_index, &common.name);
    let intervals = Rc::new(RefCell::new(make_interval_generator(
        arrival, rate, smoothness, rng_root,
    )?));
    // A `concurrency` phase is a closed loop: sessions admit as slots free,
    // with no arrival pacing.
    let arrivals = (!matches!(phase, PhaseSpec::Concurrency { .. })).then(|| intervals.clone());
    let environments = services.environment_sidecar(phase_index, clock.clone())?;
    let workload = crate::phase::agent::workload::AgentWorkload::new(
        services.clone(),
        arrivals,
        shared.session.clone(),
        environments.clone(),
    )?
    .with_arrival_stagger_ns(shared.rate_stagger_ns);
    if let Some(source) = credit_source {
        ensure!(
            common.requests.is_none(),
            "controller-owned agent phases refuse requests bounds: requests count model calls, not session credits"
        );
        ensure!(
            common.failed_request_threshold.is_none(),
            "controller-owned agent phases refuse failed_request_threshold: it counts failed model calls, not failed session credits"
        );
        let workload = workload.with_controller(source, u32::try_from(phase_index)?);
        let config = PhaseConfig::new(&common.name, PhaseKind::Profiling, StopConfig::default())
            .with_seamless(seamless_to_next)
            .with_authored_phase_index(authored_phase_index);
        let capture_ledger = crate::kernel::capture_ledger::scoped_producer().map(|producer| {
            Rc::new(producer) as Rc<dyn aiperf_workloads::scheduling::ledger_facts::LedgerSink>
        });
        let mut plan = ScheduledPhasePlan::new(
            config,
            Rc::new(workload),
            ancillary_policies(phase, endpoint_names, cancellation_rng_root)?,
        )
        .with_capture_ledger(capture_ledger)
        .with_identity_scope(identity_scope)
        .with_enforce_stop(false)
        .with_start_ns(start_ns);
        if let Some(environments) = environments {
            plan = plan.with_sidecars(vec![environments as Rc<dyn ScheduledPhaseSidecar>]);
        }
        return Ok(plan);
    }
    let workload = Rc::new(workload) as Rc<dyn Workload>;
    let policies = ancillary_policies(phase, endpoint_names, cancellation_rng_root)?;
    let controller = ramp_controller(
        phase,
        clock,
        intervals,
        shared.session.clone(),
        None,
        rng_root,
    )?;
    let config =
        phase_config(phase, seamless_to_next)?.with_authored_phase_index(authored_phase_index);
    let capture_ledger = crate::kernel::capture_ledger::scoped_producer().map(|producer| {
        Rc::new(producer) as Rc<dyn aiperf_workloads::scheduling::ledger_facts::LedgerSink>
    });
    let mut plan = ScheduledPhasePlan::new(config, workload, policies)
        .with_capture_ledger(capture_ledger)
        .with_identity_scope(identity_scope)
        .with_enforce_stop(true)
        .with_agent_request_reservation()
        .with_start_ns(start_ns)
        .with_resources(shared.phase.clone())
        .with_controller(controller);
    if let Some(environments) = environments {
        plan = plan.with_sidecars(vec![environments as Rc<dyn ScheduledPhaseSidecar>]);
    }
    Ok(plan)
}

/// Resolve the optional metric-slice duration (seconds → i64 ns). `field` names the
/// duration in the representability error so scheduled (`"duration"`) and offline
/// (`"metrics slice duration"`) callers preserve their exact messages. Shared by the
/// scheduled and offline metrics-config builders.
pub fn resolve_slice_duration_ns(
    slice_duration_seconds: Option<f64>,
    field: &str,
) -> Result<Option<i64>> {
    slice_duration_seconds
        .map(|seconds| {
            ensure!(seconds > 0.0, "metrics slice duration must be positive");
            ensure!(
                seconds.is_finite()
                    && seconds >= 0.0
                    && seconds * 1_000_000_000.0 < i64::MAX as f64,
                "{field} must be finite, non-negative, and representable in nanoseconds"
            );
            Ok((seconds * 1_000_000_000.0).round_ties_even() as i64)
        })
        .transpose()
}

/// Resolve and validate the configured SLO thresholds against the native metric
/// catalog. Shared by the scheduled and offline metrics-config builders.
pub fn resolve_slos(spec: &MetricsSpec) -> Result<Vec<SloThreshold>> {
    let mut slos = Vec::with_capacity(spec.slos.len());
    for (name, value) in &spec.slos {
        ensure!(value.is_finite(), "SLO {name:?} threshold must be finite");
        let metric = CATALOG
            .iter()
            .find(|metric| metric.tag.as_str() == name)
            .ok_or_else(|| anyhow!("SLO metric {name:?} is not in the native metric catalog"))?;
        ensure!(
            metric.kind == aiperf_core::model::metrics::MetricType::Record
                && !metric
                    .flags
                    .contains(aiperf_core::model::metrics::MetricFlags::NO_INDIVIDUAL_RECORDS),
            "SLO metric {name:?} does not produce one value per request"
        );
        slos.push(SloThreshold::from_display(metric.tag, *value)?);
    }
    Ok(slos)
}

/// Whether a run's live result-map projection computes sweep-line curves
/// ([`MetricsConfig::live_sweeps`]).
///
/// Only the terminal dashboard renders the sweep family. The local browser view
/// bound by `--api-port` renders whichever live rows it receives, so a simple or
/// headless run omits the family there just as the oracle does. Every other
/// configuration also skips the sweep reduction on each live tick. A run without
/// a runtime section has no dashboard and no API port.
pub fn live_sweeps_for_runtime(
    runtime: Option<&aiperf_core::config::model::runtime::Runtime>,
) -> bool {
    runtime
        .is_some_and(|runtime| runtime.ui == aiperf_core::config::model::runtime::UiType::Dashboard)
}

pub fn metrics_config(
    spec: &MetricsSpec,
    use_server_token_count: bool,
    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
    live_sweeps: bool,
    disable_on_accuracy: bool,
) -> Result<MetricsConfig> {
    let slice_duration_ns = resolve_slice_duration_ns(spec.slice_duration_seconds, "duration")?;
    let slos = resolve_slos(spec)?;
    // The parent resolves AIPERF_METRICS_TDIGEST_COMPRESSION into the
    // typed run; validate here too so a direct typed run outside the oracle's
    // inclusive 20..=10000 bounds fails closed before any request is sent.
    let tdigest_compression = match spec.tdigest_compression {
        Some(compression) => {
            ensure!(
                (20..=10_000).contains(&compression),
                "metrics.tdigest_compression must be an integer from 20 to 10000 \
                 (AIPERF_METRICS_TDIGEST_COMPRESSION); got {compression}"
            );
            compression
        }
        None => aiperf_core::model::report::sketch::DEFAULT_COMPRESSION as u32,
    };
    let storage_mode = if spec.sketch {
        aiperf_core::model::metrics::MetricsStorageMode::Sketch {
            compression: f64::from(tdigest_compression),
        }
    } else {
        aiperf_core::model::metrics::MetricsStorageMode::Exact
    };
    let steady_state = aiperf_core::model::metrics::SteadyStateConfig {
        enabled: spec.steady_state.enabled,
        fraction: spec
            .steady_state
            .fraction
            .unwrap_or(aiperf_core::model::metrics::DEFAULT_STEADY_STATE_FRACTION),
        hybrid_latency: spec.steady_state.hybrid_latency,
    };
    let defaults = MetricsConfig::default();
    Ok(MetricsConfig {
        visibility,
        slice_duration_ns,
        slos,
        usage_diff_threshold_pct: spec
            .usage_diff_threshold_pct
            .unwrap_or(defaults.usage_diff_threshold_pct),
        osl_mismatch_threshold_pct: spec
            .osl_mismatch_threshold_pct
            .unwrap_or(defaults.osl_mismatch_threshold_pct),
        osl_mismatch_max_tokens: spec
            .osl_mismatch_max_tokens
            .unwrap_or(defaults.osl_mismatch_max_tokens),
        disable_on_accuracy,
        use_server_token_count,
        prefer_server_output_token_count: false,
        storage_mode,
        steady_state,
        run_capabilities,
        live_sweeps,
    })
}

/// Resolve a configured artifact `relative` path against `root`, rejecting an
/// empty or absolute path for the named `field`.
pub fn artifact_path(root: &Path, relative: &Path, field: &str) -> Result<PathBuf> {
    ensure!(
        !relative.as_os_str().is_empty() && !relative.is_absolute(),
        "artifact {field} must be a non-empty relative path"
    );
    ensure!(
        relative
            .components()
            .all(|component| matches!(component, Component::Normal(_))),
        "artifact {field} cannot contain parent, root, or current-directory components"
    );
    Ok(root.join(relative))
}

fn paced_phase_pools(
    phase: &PhaseSpec,
    shared: &NativeScheduledResources,
) -> (Option<Rc<SlotPool>>, Option<Rc<SlotPool>>) {
    let adaptive_dimension = |dimension| {
        phase
            .common()
            .adaptive_scale
            .as_ref()
            .is_some_and(|adaptive| {
                matches!(
                    (&adaptive.control_variable, dimension),
                    (
                        AdaptiveControlVariableSpec::Concurrency,
                        AdaptiveControlVariableSpec::Concurrency
                    ) | (
                        AdaptiveControlVariableSpec::PrefillConcurrency,
                        AdaptiveControlVariableSpec::PrefillConcurrency
                    )
                )
            })
    };
    // A run-wide pool can belong only to another phase. No-cap phases bypass
    // that dimension, matching the oracle's disabled concurrency manager.
    let session = (phase.concurrency().is_some()
        || adaptive_dimension(AdaptiveControlVariableSpec::Concurrency))
    .then(|| shared.session.clone())
    .flatten();
    let prefill = (phase.common().prefill_concurrency.is_some()
        || adaptive_dimension(AdaptiveControlVariableSpec::PrefillConcurrency))
    .then(|| shared.prefill.clone())
    .flatten();
    (session, prefill)
}

/// Build one phase's plan for a worker group under **controller-owned**
/// routing: the schedule is the controller's, and this phase's workload only
/// executes the credits it is handed.
///
/// This is the short-circuit of
/// [`build_native_scheduled_phase_plan_with_source_factory`], not a variant of
/// it. Everything that function derives from the phase's authored shape —
/// arrival intervals, admission pools, ramps, adaptive extensions, stop bounds
/// — belongs to the controller's single issuer in this mode, so deriving it
/// here as well would give the run two admission authorities. What survives is
/// what is genuinely worker-group-local: the phase's identity and kind, its
/// cancellation and endpoint-selection policies, and its conversation source.
///
/// Fails closed on a phase shape the controller's issuer does not model.
/// `IssuerPhase` expresses a request budget, a concurrency and prefill-
/// concurrency cap, a `sessions`-started or `duration` stop bound, a
/// fixed-or-jittered (`Poisson`/`Gamma`) arrival rate, the ramp/rate-series
/// actuators over those, and an `adaptive_scale` controller over the same
/// admission state. Running any other shape here would silently execute a
/// controller-paced arrival stream under a name that promises authored
/// timestamps or an authored user population.
///
/// # The adaptive return value
///
/// A phase authoring `adaptive_scale` yields a [`SharedWindowSampler`] beside
/// its plan. The controller owns the adaptive *controller*; this worker group
/// owns the *measurement*, and this is the sampler its record processor feeds.
/// It is returned rather than registered here because the caller replaces this
/// plan's record processors wholesale with its own capture pipeline, so the
/// adaptive processor has to join that list at the call site.
#[cfg(feature = "distributed")]
#[allow(clippy::too_many_arguments)]
pub fn build_controller_credit_phase_plan(
    phase_index: usize,
    // Original authored position of this phase; see
    // [`build_native_scheduled_phase_plan_with_source_factory`].
    authored_phase_index: Option<usize>,
    phase: &PhaseSpec,
    seamless_to_next: bool,
    view: &aiperf_workloads::dataset::ResidentDatasetView,
    primary_model: &str,
    default_output_tokens: usize,
    dataset_rng_root: RngRoot,
    rng_root: RngRoot,
    // Sampling selects between the run and dataset roots above. The only timing
    // stream owned here is cancellation; arrival, ramp, and admission timing
    // belong to the controller's single issuer.
    cancellation_rng_root: RngRoot,
    source_factory: &dyn NativeConversationSourceFactory,
    tokenizer: Arc<dyn TextTokenizer>,
    clock: Rc<dyn Clock>,
    start_ns: i64,
    endpoint_names: &[String],
    credit_source: Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>,
    ordinals: Rc<aiperf_workloads::scheduling::credit_work::ControllerOrdinalLedger>,
) -> Result<(
    ScheduledPhasePlan,
    Option<aiperf_workloads::adaptive::SharedWindowSampler>,
)> {
    // A fixed schedule's arrival timing is the controller's too; this group
    // resolves its credits over the same offset-window-filtered corpus the
    // controller's schedule indexes. Every other shape addresses the whole
    // corpus.
    let phase_view = match phase {
        PhaseSpec::Concurrency { .. }
        | PhaseSpec::Poisson { .. }
        | PhaseSpec::NeymanScott { .. }
        | PhaseSpec::BartlettLewis { .. }
        | PhaseSpec::Cox { .. }
        | PhaseSpec::Gamma { .. }
        | PhaseSpec::Constant { .. }
        | PhaseSpec::UserCentric { .. } => view.clone(),
        PhaseSpec::FixedSchedule {
            start_offset,
            end_offset,
            ..
        } => view.filter_first_turn_window(*start_offset, *end_offset)?,
        // The controller runs the agentic driver (lane plan, recycling, warmup
        // handoff, join gates, phase-start alignment) and hands this group one
        // node at a time; the group rebuilds each node over the whole compiled
        // dataset by template id.
        PhaseSpec::AgenticReplay { .. } => view.clone(),
        PhaseSpec::SourcePaced { .. } => bail!(
            "controller-owned routing does not model the source_paced phase {:?}: the graph \
             source owns its arrival pacing, which this scheduled path cannot reconstruct",
            phase.common().name
        ),
    };
    // A `user_centric` phase needs nothing built here, which is the whole
    // reason it is admissible at all: this worker group owns no arrival timing
    // under controller-owned routing, so a population simulation is expressible
    // entirely as "which credit the controller issues when". The authored
    // `users`/`rate`/`concurrency` are deliberately not read -- the controller
    // resolved them into its own per-phase cursor, and re-deriving a local
    // population here would run a second, competing simulation.
    let common = phase.common();
    // Ramps and rate series ARE modelled, but entirely at the controller: its
    // issuer spawns the actuator drivers over its own admission state. Nothing
    // is built for them here, because this worker group owns no admission at
    // all under controller-owned routing -- which is exactly why the fields can
    // be ignored rather than refused.
    //
    // `adaptive_scale` is the one exception to "nothing is built here": the
    // controller owns the decision but cannot make the measurement, because
    // every completed request exists only on the worker group that ran it. So
    // this group opens a tumbling window over exactly the records its own
    // adaptive phase would have sampled locally, and ships it periodically. The
    // authored assessment period is read here rather than shipped by the
    // controller because both sides derive it from the same authored phase.
    let adaptive = common
        .adaptive_scale
        .as_ref()
        .map(|spec| {
            aiperf_workloads::scheduling::credit_work::adaptive_window_feed(
                start_ns,
                aiperf_workloads::adaptive::positive_seconds_to_ns(
                    spec.assessment_period_seconds,
                    "adaptive assessment period",
                )?,
            )
        })
        .transpose()?;
    let phase_rng = scheduled_dataset_sampler_root(
        dataset_rng_root,
        rng_root,
        phase_index,
        configured_runtime_rng_backend(),
    );
    // `sequential: false` — the source must be the whole-corpus,
    // position-addressed one (the factory carries that selection), because the
    // controller names absolute conversation indices.
    let source = source_factory.build(
        phase_view,
        primary_model.to_owned(),
        default_output_tokens,
        phase_rng,
        tokenizer,
        false,
        // External credits own the draw frontier and resolved marker identity.
        0,
        None,
    )?;
    let mut workload = aiperf_workloads::scheduling::credit_work::ControllerCreditWorkload::new(
        credit_source,
        source,
        ordinals,
        clock,
        u32::try_from(phase_index).context("phase index must fit u32")?,
    )?;
    if matches!(phase, PhaseSpec::AgenticReplay { .. }) {
        workload = workload.with_agentic_replay(
            aiperf_workloads::scheduling::credit_work::agentic::AgenticCreditMode {
                output_token_limit: aiperf_workloads::phase_decision::agentic_replay::agentic_output_token_limit(
                    aiperf_workloads::phase_decision::agentic_replay::agentic_phase_role(phase),
                    aiperf_workloads::phase_decision::agentic_replay::agentic_max_tokens_override(phase),
                ),
            },
        );
    }
    let mut adaptive_sampler = None;
    if let Some((sampler, feed)) = adaptive {
        workload = workload.with_adaptive_window(feed);
        adaptive_sampler = Some(sampler);
    }
    let workload = Rc::new(workload) as Rc<dyn Workload>;

    // No stop bounds: this worker group does not own the phase's request
    // budget, its duration, or its session count — the controller does, and the
    // phase ends when the controller says so. A local bound derived from the
    // run-wide authored budget would stop this group after the WHOLE run's
    // request count rather than its own dynamically-placed share.
    let kind = if common.is_warmup() {
        PhaseKind::Warmup
    } else {
        PhaseKind::Profiling
    };
    let mut config = PhaseConfig::new(&common.name, kind, StopConfig::default())
        .with_seamless(seamless_to_next)
        .with_authored_phase_index(authored_phase_index);
    if let Some(threshold) = common.failed_request_threshold {
        ensure!(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "failed_request_threshold must be finite and in [0.0, 1.0], got {threshold}"
        );
        config = config.with_failed_request_threshold(Some(threshold));
    }
    config.validate()?;

    let capture_ledger = crate::kernel::capture_ledger::scoped_producer().map(|producer| {
        Rc::new(producer) as Rc<dyn aiperf_workloads::scheduling::ledger_facts::LedgerSink>
    });
    Ok((
        ScheduledPhasePlan::new(
            config,
            workload,
            ancillary_policies(phase, endpoint_names, cancellation_rng_root)?,
        )
        .with_capture_ledger(capture_ledger)
        .with_start_ns(start_ns)
        // The workload owns its own termination (the controller's phase
        // boundary); the phase runtime must not also stop it on a budget it
        // does not have.
        .with_enforce_stop(false),
        adaptive_sampler,
    ))
}

/// Resolve the run's first authored profiling cancellation block into profiling
/// phases that omit one. Warmup and explicitly authored blocks remain unchanged.
///
/// This runs before worker sharding: an early phase can inherit from a later
/// authoring phase, and every worker sees the same run default. Only policy
/// parameters are copied; each phase still constructs its own sampler with the
/// cancellation root supplied by its execution path.
pub fn inherit_profiling_cancellation(phases: &mut [PhaseSpec]) {
    let default = phases
        .iter()
        .filter(|phase| !phase.common().is_warmup())
        .find_map(|phase| phase.common().cancellation);
    let Some(default) = default else {
        return;
    };
    for phase in phases {
        let common = match phase {
            PhaseSpec::Concurrency { common, .. }
            | PhaseSpec::Poisson { common, .. }
            | PhaseSpec::NeymanScott { common, .. }
            | PhaseSpec::BartlettLewis { common, .. }
            | PhaseSpec::Cox { common, .. }
            | PhaseSpec::Gamma { common, .. }
            | PhaseSpec::Constant { common, .. }
            | PhaseSpec::UserCentric { common, .. }
            | PhaseSpec::FixedSchedule { common, .. }
            | PhaseSpec::AgenticReplay { common, .. }
            | PhaseSpec::SourcePaced { common, .. } => common,
        };
        if !common.is_warmup() && common.cancellation.is_none() {
            common.cancellation = Some(default);
        }
    }
}

#[cfg(test)]
mod preparation_tests;
#[cfg(test)]
mod tests;

pub type PhaseRuntimeParts = (
    Rc<dyn Workload>,
    Rc<RefCell<Box<dyn aiperf_workloads::adaptive::IntervalGenerator>>>,
    Option<Rc<SlotPool>>,
    Option<Rc<SlotPool>>,
    bool,
    Rc<dyn ScheduledPhaseResources>,
    Option<Rc<dyn UserTarget>>,
    Vec<Rc<dyn aiperf_core::model::exchange::dispatch::RequestObserver>>,
);
