// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf's scheduled phase runtime, hosted behind the passive seam.
//!
//! Phase plans, arrival families, lifecycle policy, stops, grace, ramps,
//! adaptive control and request accounting are AIPerf's existing scheduler
//! crates. This module owns only the composition: the follower clock, the
//! dispatcher that turns each scheduled turn into a seam submission, and the
//! diagnostics carried into the reconciled report.

use std::{cell::RefCell, path::PathBuf, rc::Rc};

use crate::adaptive::{IntervalGenerator, SlotPool, UserTarget, make_interval_generator};
use crate::multiturn::ConversationSource;
use crate::phase_decision::ramp::ramp_controller;
use crate::scheduling::fixed_schedule::{
    DatasetFixedScheduleSource, FixedScheduleConfig, FixedScheduleWorkload,
};
use crate::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use crate::scheduling::scheduled::{TurnDispatcher, Workload};
use crate::scheduling::user_centric::{UserCentricConfig, UserCentricWorkload};
use crate::timing::ScheduledPhaseController;
use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::protocol::protocol_dto::{ArrivalPattern, PhaseSpec};
use aiperf_core::rng::RngRoot;
use tokio_util::sync::CancellationToken;

use crate::hosted::{
    EmbedError, PhaseOutcome, PhaseRole, ResultSummary, SimulationSummary, executor::EmbedExecutor,
    reactor::Body,
};

/// A fresh conversation source for one phase.
///
/// It is a factory because a source owns its draw cursor and a scheduled
/// workload consumes it; a run with two phases needs two independent sources.
/// The factory receives the phase index so identities can stay unique across
/// phases. The factory itself is `Send + Sync` and shared, so one prepared
/// workload can cross to the host and build any number of participants; the
/// non-`Send` sources are built per body, at `start`.
pub type SourceFactory = std::sync::Arc<dyn Fn(usize) -> Box<dyn ConversationSource> + Send + Sync>;

#[derive(Clone)]
pub struct ScheduledPhase {
    pub spec: PhaseSpec,
    pub factory: SourceFactory,
}

/// An authored scheduled run: phases in execution order and the sources they
/// draw from.
///
/// Cloning shares only immutable prepared inputs. The one piece of shared
/// mutable state a run carries, the AgentX warmup handoff, is replaced with a
/// fresh carrier for every body (see [`ScheduledRun::fresh_body_inputs`]).
#[derive(Clone)]
pub struct ScheduledRun {
    pub seed: u64,
    pub artifact_dir: Option<PathBuf>,
    /// Participant-owned subdirectory under `artifact_dir`.
    ///
    /// The adaptive controller truncates and rewrites its events and summary on
    /// every run, so two participants must never share one directory: the
    /// second would truncate the first's artifacts, and a participant reads its
    /// outcome back from this directory. `None` keeps the authored directory for
    /// the direct scripted construction path.
    pub artifact_scope: Option<String>,
    pub endpoint_names: Vec<String>,
    pub phases: Vec<ScheduledPhase>,
    /// Each executed phase's authored origin; `None` marks a
    /// lowering-synthesized phase (the AgentX warmup barrier). Empty means
    /// every phase is authored in execution order.
    pub authored_phase_indices: Vec<Option<usize>>,
    pub agentic: Option<crate::hosted::agentic::AgenticInputs>,
    pub scrape_interval_ns: Option<i64>,
}

impl ScheduledRun {
    /// Begin an empty run. The seed reproduces arrival and ramp streams.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            artifact_dir: None,
            artifact_scope: None,
            endpoint_names: Vec::new(),
            phases: Vec::new(),
            authored_phase_indices: Vec::new(),
            agentic: None,
            scrape_interval_ns: None,
        }
    }

    /// Bind the plan's authored-origin map, one entry per executed phase, so
    /// each record exports its phase's authored position as live execution does.
    pub fn authored_phase_indices(mut self, map: Vec<Option<usize>>) -> Self {
        self.authored_phase_indices = map;
        self
    }

    /// Bind this body's participant-owned artifact subdirectory.
    pub fn artifact_scope(mut self, scope: String) -> Self {
        self.artifact_scope = Some(scope);
        self
    }

    /// Directory receiving adaptive controller artifacts. Diagnostic only;
    /// no artifact is written unless a phase authors `adaptive_scale`.
    pub fn artifact_dir(mut self, dir: PathBuf) -> Self {
        self.artifact_dir = Some(dir);
        self
    }

    /// Bind one logical graph and handoff carrier for all AgentX phases.
    pub fn agentic_inputs(mut self, inputs: crate::hosted::agentic::AgenticInputs) -> Self {
        self.agentic = Some(inputs);
        self
    }

    /// Configure the simulated server-metrics cadence.
    pub fn scrape_interval_ns(mut self, interval: i64) -> Self {
        self.scrape_interval_ns = Some(interval);
        self
    }

    /// Build the body only after the host creates its follower clock.
    pub fn into_body(self, clock: Rc<SimClock>, executor: Rc<EmbedExecutor>) -> Body {
        body(self.fresh_body_inputs(), clock, executor)
    }

    /// A copy whose per-body mutable state is new. The AgentX warmup handoff
    /// is written by a warmup phase and consumed by the profiling phase of the
    /// same body; sharing it would let one participant hand its warmup to
    /// another. Everything else a run holds is immutable prepared input.
    fn fresh_body_inputs(mut self) -> Self {
        if let Some(agentic) = &mut self.agentic {
            agentic.warmup_handoff =
                crate::phase_decision::agentic_replay::new_warmup_handoff_carrier();
        }
        self
    }

    /// Whether any phase runs the adaptive controller.
    pub fn has_adaptive(&self) -> bool {
        self.phases
            .iter()
            .any(|phase| phase.spec.common().adaptive_scale.is_some())
    }

    /// The lowered adaptive `maximum` of every phase that authors adaptive scale.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::expect_used,
        reason = "test-util accessor: validated adaptive maxima convert to f64"
    )]
    pub fn adaptive_maxima(&self) -> Vec<f64> {
        self.phases
            .iter()
            .filter_map(|phase| phase.spec.common().adaptive_scale.as_ref())
            .map(|adaptive| {
                adaptive
                    .maximum_as_f64()
                    .expect("validated adaptive maximum must convert to f64")
            })
            .collect()
    }

    /// Apply a load overlay to every profiling phase, or refuse it.
    pub fn apply_load(&mut self, overlay: &crate::hosted::LoadOverlay) -> Result<(), EmbedError> {
        let mut specs: Vec<PhaseSpec> = self.phases.iter().map(|p| p.spec.clone()).collect();
        crate::hosted::load::apply(overlay, &mut specs)?;
        for (phase, spec) in self.phases.iter_mut().zip(specs) {
            phase.spec = spec;
        }
        Ok(())
    }

    /// Append one authored phase and the source it draws from.
    pub fn phase(mut self, spec: PhaseSpec, factory: SourceFactory) -> Self {
        self.phases.push(ScheduledPhase { spec, factory });
        self
    }

    /// Build a scripted test participant without the public preparation path.
    #[cfg(any(test, feature = "test-util"))]
    pub fn participant(
        self,
        disclosure: crate::hosted::HostDisclosure,
    ) -> Result<crate::hosted::HostedWorkload, EmbedError> {
        if !crate::hosted::disclosure_is_valid(&disclosure) {
            return Err(EmbedError::Unsupported {
                what: "host disclosure".into(),
                why: "labels and fact strings must be printable, nonempty, and at most 1024 bytes"
                    .into(),
            });
        }
        Ok(crate::hosted::HostedWorkload::from_body(
            crate::hosted::reactor::BodyFactory::new(move |clock, executor| {
                self.clone().into_body(clock, executor)
            }),
            disclosure,
        ))
    }
}

pub fn body(run: ScheduledRun, clock: Rc<SimClock>, executor: Rc<EmbedExecutor>) -> Body {
    Box::pin(async move {
        let origin = clock.now_ns();
        let _scrape = crate::hosted::scrape::ScrapeSchedule::start(
            run.scrape_interval_ns,
            clock.clone(),
            executor.clone(),
        )?;
        let has_adaptive = run
            .phases
            .iter()
            .any(|phase| phase.spec.common().adaptive_scale.is_some());
        if has_adaptive
            && !run
                .artifact_dir
                .as_ref()
                .is_some_and(|dir| dir.is_absolute())
        {
            return Err(EmbedError::Unsupported {
                what: "adaptive artifact directory".into(),
                why: "hosted adaptive runs require an explicit absolute artifact directory".into(),
            });
        }
        // Non-adaptive phases do not write controller artifacts. A participant
        // owns a subdirectory of the authored directory, so its controller
        // artifacts and the outcome read back below are its own. The scope tree
        // is created beneath a held descriptor: lineage intermediates are shared
        // (opened if present, created otherwise), the participant leaf is
        // created exclusively, and a linked component is refused, never followed.
        let artifact_root = run.artifact_dir.clone();
        let artifact_scope = run.artifact_scope.clone();
        // Only an adaptive run writes controller artifacts; a non-adaptive
        // participant must not claim an artifact directory it will never use.
        let artifact_dir = if has_adaptive {
            match (artifact_root.as_deref(), artifact_scope.as_deref()) {
                (Some(root), Some(scope)) => create_scoped_artifact_dir(root, scope)?,
                // Only the direct scripted construction path omits a scope;
                // every prepared participant carries one.
                #[cfg(any(test, feature = "test-util"))]
                (Some(root), None) => root.to_owned(),
                #[cfg(not(any(test, feature = "test-util")))]
                (Some(_), None) => {
                    return Err(EmbedError::Unsupported {
                        what: "adaptive artifact scope".into(),
                        why: "a prepared adaptive participant must carry an artifact scope".into(),
                    });
                }
                (None, _) => PathBuf::new(),
            }
        } else {
            PathBuf::new()
        };
        let artifact_dir = artifact_dir.as_path();
        let specs: Vec<PhaseSpec> = run.phases.iter().map(|phase| phase.spec.clone()).collect();
        if !run.authored_phase_indices.is_empty() && run.authored_phase_indices.len() != specs.len()
        {
            return Err(lowering(format!(
                "the authored-origin map has {} entries for {} scheduled phases",
                run.authored_phase_indices.len(),
                specs.len()
            )));
        }
        let seamless: Vec<bool> = (0..specs.len())
            .map(|index| crate::scheduled_phase::policy::phase_seamless_to_next(&specs, index))
            .collect();
        let rng = RngRoot::new(Some(run.seed));
        // One detector per hosted body, not one per phase or source factory.
        let identity_mint: Rc<RefCell<aiperf_core::dispatch::identity::IdentityMint>> =
            Default::default();
        let agentic = run
            .agentic
            .map(crate::hosted::agentic::AgenticInputs::into_local);
        let mut plans = Vec::with_capacity(specs.len());
        let mut metas = Vec::with_capacity(specs.len());
        let mut profiling_index = 0usize;
        let mut adaptive_phase: Option<String> = None;
        for (index, phase) in run.phases.into_iter().enumerate() {
            let spec = phase.spec;
            let common = spec.common();
            let role = if common.is_warmup() {
                PhaseRole::Warmup
            } else {
                PhaseRole::Profiling
            };
            let excluded = common.exclude_from_results;
            if adaptive_phase.is_none() && common.adaptive_scale.is_some() {
                adaptive_phase = Some(common.name.clone());
            }
            let mut source = (phase.factory)(index);
            let identity_scope = aiperf_core::dispatch::identity::IdentityScope {
                seed: run.seed,
                phase: format!("phase:{index}"),
                lane: source.identity_lane(),
                mint: identity_mint.clone(),
            };
            let basis = source
                .configure_identity(run.seed, &identity_scope.phase, identity_mint.clone())
                .map_err(lowering)?;
            if basis != crate::multiturn::IdentityBasis::RunWide {
                return Err(EmbedError::Unsupported {
                    what: "source identity basis".into(),
                    why: "hosted composition requires RunWide identity custody; LocalDeclared is direct-only".into(),
                });
            }
            let parts = build_workload(&spec, source, run.seed, rng, agentic.as_ref())?;
            let controller: Rc<dyn ScheduledPhaseController> = ramp_controller(
                &spec,
                clock.clone(),
                parts.intervals.clone(),
                parts.session.clone(),
                parts.prefill.clone(),
                rng,
            )
            .map_err(lowering)?;
            let profiling_idx = if excluded {
                None
            } else {
                let current = profiling_index;
                profiling_index += 1;
                Some(current)
            };
            let metrics_phase = if common.is_warmup() {
                aiperf_core::model::metrics::Phase::Warmup
            } else {
                aiperf_core::model::metrics::Phase::Profiling
            };
            // The live scheduled runtime labels each phase's records with this
            // same identity (`phase_identity_from_spec` over the plan's origin
            // map and the results-inclusion profiling index).
            let authored_phase_index = if run.authored_phase_indices.is_empty() {
                Some(index)
            } else {
                run.authored_phase_indices[index]
            };
            let scheduled_phase = crate::hosted::executor::ScheduledRecordPhase {
                phase: metrics_phase,
                schedule_clock: parts.schedule_clock.clone(),
                identity: Rc::new(
                    crate::scheduling::phase_identity::phase_identity_from_spec(
                        &spec,
                        index,
                        authored_phase_index,
                        profiling_idx,
                    )
                    .record_identity(),
                ),
            };
            let mut config = crate::scheduled_phase::policy::phase_config(&spec, seamless[index])
                .map_err(lowering)?
                .with_phase_index(index);
            if let Some((turns, sessions)) = parts.fixed_dimensions {
                config.stop.total_expected_requests = Some(
                    config
                        .stop
                        .total_expected_requests
                        .map_or(turns, |cap| cap.min(turns)),
                );
                config.stop.expected_num_sessions = Some(sessions);
            }
            let scope = Rc::new(PhaseScope {
                state: executor.state.clone(),
                issued: Default::default(),
                in_results: role == PhaseRole::Profiling && !excluded,
                collect_adaptive: common.adaptive_scale.is_some(),
                has_credit_timestamp: parts.workload.has_credit_timestamps(),
                scheduled_phase,
            });
            let mut sidecars: Vec<Rc<dyn crate::scheduling::phase_sidecar::ScheduledPhaseSidecar>> =
                vec![Rc::new(PhaseTerminalBarrier {
                    scope: scope.clone(),
                    executor: executor.clone(),
                })];
            if run.scrape_interval_ns.is_some() {
                sidecars.push(Rc::new(
                    crate::hosted::server_metrics::MetricsPhaseSidecar::new(
                        executor.server_metrics.clone(),
                        executor.state.clone(),
                        index,
                        common.name.clone(),
                        metrics_phase,
                        profiling_idx,
                    ),
                ));
            }
            let policies =
                crate::scheduled_phase::policy::ancillary_policies(&spec, &run.endpoint_names, rng)
                    .map_err(lowering)?;
            let extension = crate::scheduled_phase::adaptive::adaptive_runtime_extension(
                &spec,
                crate::hosted::HOSTED_PRODUCER,
                artifact_dir,
                Some(index),
                profiling_idx,
                None,
                parts.intervals,
                parts.session,
                parts.prefill,
                parts.user_target,
                Some(executor.clone()),
                None,
            )
            .map_err(lowering)?;
            let mut plan = crate::scheduled_phase::runtime::ScheduledPhasePlan::new(
                config,
                parts.workload,
                policies,
            )
            .with_identity_scope(identity_scope)
            .with_enforce_stop(parts.enforce_stop)
            .with_start_ns(origin)
            .with_resources(Rc::new(crate::scheduled_phase::NoopScheduledPhaseResources))
            .with_controller(controller)
            .with_additional_observers(vec![scope])
            .with_sidecars(sidecars);
            if let Some(mut extension) = extension {
                let owned = Rc::get_mut(&mut extension).ok_or_else(|| EmbedError::Unsupported {
                    what: "shared hosted adaptive configuration".into(),
                    why: "adaptive correlation origin could not be injected because the extension is shared; construct the extension per run before sharing it".into(),
                })?;
                // Hosted phases retain their synthetic runtime origin for
                // diagnostics, but neither artifacts nor reports claim a wall
                // origin. The shared builder also clears any virtual placeholder.
                owned.config.correlation.runtime_origin_ns = Some(origin);
                owned.config.correlation.wall_clock_origin_ns = None;
                plan = plan.with_runtime_extension(extension);
            }
            plans.push(plan);
            metas.push(PhaseMeta {
                name: common.name.clone(),
                role,
                exclude_from_results: excluded,
                seamless: seamless[index],
            });
        }
        let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(EmbedDispatcher {
            executor: executor.clone(),
        });
        let report = crate::scheduled_phase::runtime::run_scheduled_phases(
            plans,
            clock,
            dispatcher,
            Rc::new(crate::timing::NoopPhaseObserver),
            executor.native_results,
        )
        .await
        .map_err(|error| runtime_error(error, &executor.state.borrow()))?;
        let adaptive = adaptive_outcome(
            artifact_root.as_deref().unwrap_or(std::path::Path::new("")),
            artifact_scope.as_deref(),
            adaptive_phase.as_deref(),
            Some(origin),
        );
        let phases = report
            .phases
            .iter()
            .map(|stats| {
                // Missing authored metadata is a composition defect; never
                // substitute another phase's identity.
                let meta = metas.get(stats.phase_index).ok_or_else(|| {
                    // Raised after the phases ran, so it is an execution
                    // failure, not a lowering failure.
                    EmbedError::Execution(Box::new(std::io::Error::other(format!(
                        "phase {} has no authored metadata ({} phases)",
                        stats.phase_index,
                        metas.len()
                    ))))
                })?;
                Ok(PhaseOutcome {
                    name: meta.name.clone(),
                    role: meta.role,
                    exclude_from_results: meta.exclude_from_results,
                    seamless: meta.seamless,
                    requests_sent: stats.requests_sent,
                    requests_completed: stats.requests_completed,
                    requests_cancelled: stats.requests_cancelled,
                    sessions_started: stats.sent_sessions,
                    request_errors: stats.request_errors,
                    duration_expired: stats.timeout_triggered,
                    grace_expired: stats.grace_period_timeout_triggered,
                    completion_reason: stats
                        .completion_reason
                        .map(|reason| completion_reason(reason).into()),
                })
            })
            .collect::<Result<Vec<_>, EmbedError>>()?;
        executor.set_summary(SimulationSummary {
            phases,
            results: ResultSummary::default(),
            adaptive,
        });
        Ok(())
    })
}

/// Published spellings are an artifact contract, not enum Debug output.
pub fn completion_reason(reason: crate::timing::PhaseCompletionReason) -> &'static str {
    use crate::timing::PhaseCompletionReason;
    match reason {
        PhaseCompletionReason::Completed => "Completed",
        PhaseCompletionReason::GraceTimeout => "GraceTimeout",
        PhaseCompletionReason::Cancelled => "Cancelled",
        PhaseCompletionReason::ForceCompleted => "ForceCompleted",
        PhaseCompletionReason::Failed => "Failed",
    }
}

pub struct PhaseMeta {
    pub name: String,
    pub role: PhaseRole,
    pub exclude_from_results: bool,
    pub seamless: bool,
}

/// Capture the immutable phase scope at scheduler issuance, before placement
/// spawns the dispatch future. Overlapping phases never share a mutable flag.
pub struct PhaseScope {
    pub state: Rc<RefCell<crate::hosted::executor::State>>,
    pub issued: RefCell<std::collections::BTreeSet<crate::hosted::RequestId>>,
    pub in_results: bool,
    pub collect_adaptive: bool,
    /// Source-owned credit eligibility, including genuine fixed-schedule credits.
    pub has_credit_timestamp: bool,
    /// The phase columns every request this phase issues exports.
    pub scheduled_phase: crate::hosted::executor::ScheduledRecordPhase,
}

impl aiperf_core::model::exchange::dispatch::RequestObserver for PhaseScope {
    fn on_arrival(&self, uuid: uuid::Uuid, issued_ns: i64, _: usize, _: usize) {
        self.issued
            .borrow_mut()
            .insert(crate::hosted::RequestId::from_uuid_bytes(*uuid.as_bytes()));
        self.state.borrow_mut().issued_scopes.insert(
            crate::hosted::RequestId::from_uuid_bytes(*uuid.as_bytes()),
            crate::hosted::executor::IssuedScope {
                issued_ns,
                has_credit_timestamp: self.has_credit_timestamp,
                worker_drop_ns: None,
                authored_schedule_ns: None,
                authored_schedule_at_ns: None,
                in_results: self.in_results,
                collect_adaptive: self.collect_adaptive,
                scheduled_phase: Some(self.scheduled_phase.clone()),
            },
        );
    }

    fn on_admit(&self, uuid: uuid::Uuid, drop_ns: i64, _: usize) {
        // Only an actual source-owned worker callback can establish this hop.
        // The hosted engine's Admitted observation never calls this observer.
        let id = crate::hosted::RequestId::from_uuid_bytes(*uuid.as_bytes());
        let mut state = self.state.borrow_mut();
        let invalid = match state.issued_scopes.get_mut(&id) {
            Some(scope) if scope.worker_drop_ns.is_none() && drop_ns >= scope.issued_ns => {
                scope.worker_drop_ns = Some(drop_ns);
                false
            }
            _ => true,
        };
        if invalid {
            state.error.get_or_insert(crate::hosted::ContractViolation::Lifecycle {
                id,
                rule: "worker drop requires a prior source issue and occurs only once before handoff",
            });
        }
    }
    fn on_token(&self, _: uuid::Uuid, _: i64) {}
    fn on_terminal(
        &self,
        _: uuid::Uuid,
        _: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    ) {
    }
}

/// The native scheduler can settle a dropped dispatch future before the
/// simulated engine acknowledges cancellation. Keep that phase's real engine
/// obligations at its finalization barrier, without changing the live runtime.
pub struct PhaseTerminalBarrier {
    pub scope: Rc<PhaseScope>,
    pub executor: Rc<EmbedExecutor>,
}

impl crate::scheduling::phase_sidecar::ScheduledPhaseSidecar for PhaseTerminalBarrier {
    fn start(&self) -> crate::timing::LocalPhaseFuture<anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn on_phase_start(&self, phase_start_ns: i64) {
        if let Some(clock) = &self.scope.scheduled_phase.schedule_clock {
            clock.phase_start_ns.set(Some(phase_start_ns));
        }
    }

    fn finish(&self) -> crate::timing::LocalPhaseFuture<anyhow::Result<()>> {
        let issued = std::mem::take(&mut *self.scope.issued.borrow_mut());
        let executor = self.executor.clone();
        Box::pin(async move {
            executor.wait_for_terminals(&issued).await?;
            Ok(())
        })
    }
}

pub struct WorkloadParts {
    pub workload: Rc<dyn Workload>,
    pub intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
    pub session: Option<Rc<SlotPool>>,
    pub prefill: Option<Rc<SlotPool>>,
    pub user_target: Option<Rc<dyn UserTarget>>,
    pub enforce_stop: bool,
    pub fixed_dimensions: Option<(u64, u64)>,
    pub schedule_clock: Option<Rc<crate::hosted::executor::ScheduledClock>>,
}

pub fn build_workload(
    spec: &PhaseSpec,
    source: Box<dyn ConversationSource>,
    seed: u64,
    rng: RngRoot,
    agentic: Option<
        &crate::hosted::agentic::AgenticInputs<Rc<Vec<crate::scheduling::agentic_tree::TreeSpec>>>,
    >,
) -> Result<WorkloadParts, EmbedError> {
    let common = spec.common();
    match spec {
        PhaseSpec::Concurrency { .. }
        | PhaseSpec::Poisson { .. }
        | PhaseSpec::NeymanScott { .. }
        | PhaseSpec::BartlettLewis { .. }
        | PhaseSpec::Cox { .. }
        | PhaseSpec::Gamma { .. }
        | PhaseSpec::Constant { .. } => {
            let (arrival, rate, smoothness) =
                spec.request_arrival()
                    .ok_or_else(|| EmbedError::Unsupported {
                        what: "request-rate phase arrival".into(),
                        why: "a request-rate phase authored no arrival policy".into(),
                    })?;
            let workload = RequestRateWorkload::new(
                RequestRateConfig {
                    arrival_pattern: arrival,
                    request_rate: rate,
                    arrival_smoothness: smoothness,
                    session_concurrency: spec.concurrency(),
                    prefill_concurrency: common.prefill_concurrency,
                    seed,
                },
                source,
            )
            .map_err(lowering)?;
            let intervals = workload.intervals();
            let session = workload.session_slots();
            let prefill = workload.prefill_slots();
            Ok(WorkloadParts {
                workload: Rc::new(workload),
                intervals,
                session,
                prefill,
                user_target: None,
                enforce_stop: true,
                fixed_dimensions: None,
                schedule_clock: None,
            })
        }
        PhaseSpec::UserCentric {
            rate,
            users,
            concurrency,
            ..
        } => {
            let workload = Rc::new(
                UserCentricWorkload::new(
                    UserCentricConfig {
                        num_users: *users,
                        request_rate: *rate,
                        concurrency: *concurrency,
                        prefill_concurrency: common.prefill_concurrency,
                    },
                    source,
                    crate::scheduled_phase::policy::credit_phase(spec),
                )
                .map_err(lowering)?,
            );
            let session = workload.session_slots();
            let prefill = workload.prefill_slots();
            let user_target: Rc<dyn UserTarget> = Rc::new(workload.control());
            let intervals: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(
                make_interval_generator(ArrivalPattern::ConcurrencyBurst, None, None, rng)
                    .map_err(lowering)?,
            ));
            Ok(WorkloadParts {
                workload,
                intervals,
                session,
                prefill,
                user_target: Some(user_target),
                enforce_stop: true,
                fixed_dimensions: None,
                schedule_clock: None,
            })
        }
        PhaseSpec::FixedSchedule {
            auto_offset,
            start_offset,
            ..
        } => {
            let schedule_source = Rc::new(
                DatasetFixedScheduleSource::new(FixedScheduleConfig {
                    auto_offset_timestamps: *auto_offset,
                    start_offset_ms: *start_offset,
                })
                .map_err(lowering)?,
            );
            let session = spec
                .concurrency()
                .map(|limit| Rc::new(SlotPool::new(limit)));
            let prefill = common
                .prefill_concurrency
                .map(|limit| Rc::new(SlotPool::new(limit)));
            // An uncapped replay follows every turn, rather than one request
            // per root. Capture dimensions before moving the source; the phase
            // preserves a tighter authored wire cap.
            let (turns, sessions) =
                source
                    .conversations()
                    .fold((0_u64, 0_u64), |(turns, sessions), conversation| {
                        (turns + conversation.turns.len() as u64, sessions + 1)
                    });
            let workload = FixedScheduleWorkload::new(
                source,
                schedule_source,
                crate::scheduled_phase::policy::credit_phase(spec),
            )
            .map_err(lowering)?
            .with_admission(session.clone(), prefill.clone());
            let schedule_clock = Rc::new(crate::hosted::executor::ScheduledClock {
                schedule_zero_ms: workload.schedule().schedule_zero_ms,
                phase_start_ns: std::cell::Cell::new(None),
            });
            let intervals: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(
                make_interval_generator(ArrivalPattern::ConcurrencyBurst, None, None, rng)
                    .map_err(lowering)?,
            ));
            Ok(WorkloadParts {
                workload: Rc::new(workload),
                intervals,
                session,
                prefill,
                user_target: None,
                enforce_stop: false,
                fixed_dimensions: Some((turns, sessions)),
                schedule_clock: Some(schedule_clock),
            })
        }
        PhaseSpec::AgenticReplay { .. } => {
            let inputs = agentic.ok_or_else(|| {
                lowering(
                    "AgenticReplay requires run-scoped tree facts, lane plan and warmup handoff",
                )
            })?;
            let workload = crate::hosted::agentic::workload(spec, source, inputs)?;
            let intervals = Rc::new(RefCell::new(
                make_interval_generator(ArrivalPattern::ConcurrencyBurst, None, None, rng)
                    .map_err(lowering)?,
            ));
            Ok(WorkloadParts {
                workload,
                intervals,
                session: None,
                prefill: None,
                user_target: None,
                enforce_stop: false,
                fixed_dimensions: None,
                schedule_clock: None,
            })
        }
        PhaseSpec::SourcePaced { .. } => Err(EmbedError::Unsupported {
            what: format!("scheduled phase {:?}", common.name),
            why: "source-paced phases require the graph runtime".into(),
        }),
    }
}

pub fn runtime_error(error: anyhow::Error, state: &crate::hosted::executor::State) -> EmbedError {
    // Dispatch errors may have been converted into a scheduler failure. The
    // retained first engine-contract fault outranks that secondary symptom.
    if let Some(cause) = state.failure() {
        return cause;
    }
    for cause in error.chain() {
        if let Some(cause) = cause.downcast_ref::<crate::hosted::ContractViolation>() {
            return cause.clone().into();
        }
        if let Some(EmbedError::Contract(cause)) = cause.downcast_ref::<EmbedError>() {
            return cause.clone().into();
        }
    }
    EmbedError::Execution(error.into())
}

pub fn lowering<E: std::fmt::Display>(error: E) -> EmbedError {
    EmbedError::Lowering(Box::new(std::io::Error::other(error.to_string())))
}

pub struct EmbedDispatcher {
    pub executor: Rc<EmbedExecutor>,
}

#[async_trait::async_trait(?Send)]
impl TurnDispatcher for EmbedDispatcher {
    fn supports_transport_start(&self) -> bool {
        true
    }

    async fn finish_reports(&self) -> anyhow::Result<()> {
        self.executor.wait_for_reports().await?;
        Ok(())
    }

    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let outcome = self
            .executor
            .execute_scheduled_turn(turn, on_first_token, None, CancellationToken::new())
            .await?
            .ok_or_else(|| anyhow::anyhow!("a non-cancellable scheduled dispatch was withdrawn"))?;
        Ok(outcome.result?.outcome)
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        let outcome = self
            .executor
            .execute_scheduled_turn(turn, on_first_token, None, cancellation)
            .await?;
        match outcome {
            Some(outcome) => Ok(Some(outcome.result?.outcome)),
            None => Ok(None),
        }
    }

    async fn dispatch_turn_with_start(
        &self,
        turn: TurnToSend,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let outcome = self
            .executor
            .execute_scheduled_turn(
                turn,
                on_first_token,
                Some(on_transport_start),
                CancellationToken::new(),
            )
            .await?
            .ok_or_else(|| anyhow::anyhow!("a non-cancellable scheduled dispatch was withdrawn"))?;
        Ok(outcome.result?.outcome)
    }

    async fn dispatch_turn_cancellable_with_start(
        &self,
        turn: TurnToSend,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        self.executor
            .execute_scheduled_turn(turn, on_first_token, Some(on_transport_start), cancellation)
            .await?
            .map(|outcome| outcome.result.map(|result| result.outcome))
            .transpose()
    }
}

/// Read the adaptive terminal outcome and attach the hosted phase's diagnostic
/// runtime origin from `phase_start_ns`, not the summary. A simulated run's
/// wall-clock origin is absent, matching the artifacts' lack of UTC projection.
pub fn adaptive_outcome(
    artifact_root: &std::path::Path,
    artifact_scope: Option<&str>,
    phase_name: Option<&str>,
    phase_start_ns: Option<i64>,
) -> Option<crate::hosted::AdaptiveOutcome> {
    let phase_name = phase_name?;
    let summary = read_adaptive_summary(artifact_root, artifact_scope, phase_name);
    let (status, control_variable, final_control_value) = match &summary {
        Ok(value) => (
            value["status"].as_str().unwrap_or("summary_invalid"),
            value["control_variable"].as_str().unwrap_or("unknown"),
            value["control_value"].as_f64(),
        ),
        Err(label) => (*label, "not_measured", None),
    };
    Some(crate::hosted::AdaptiveOutcome {
        control_variable: control_variable.to_owned(),
        status: status.to_owned(),
        final_control_value,
        correlation: crate::hosted::CorrelationDiagnostic {
            runtime_origin_ns: phase_start_ns,
            wall_clock_origin_ns: None,
            diagnostic: true,
        },
    })
}

/// Create this participant's artifact directory tree, exclusively.
///
/// The authored root is opened without following its final entry. Intermediate
/// lineage components (`fork-<a>`…) are opened if they already exist — siblings
/// and nested forks share their ancestors — and created otherwise; only the
/// leaf `participant-<m>` is created exclusively, because a participant
/// position is claimed once. Every open is descriptor-relative and no-follow,
/// so a planted link at any component is refused.
///
/// A failure performs no pathname rollback: the refusal names the prefix that
/// failed and lists the directories this call recorded as created and left in
/// place (see [`note_leftover_scope_dirs`] for why the list is not exhaustive).
///
/// The directory is claimed at `start`, not at `participant`: the ordinal is
/// fixed when the host builds the participant, but a preparation that is never
/// started writes nothing.
pub fn create_scoped_artifact_dir(
    root: &std::path::Path,
    scope: &str,
) -> Result<std::path::PathBuf, EmbedError> {
    claim_scope(root, scope, |_| {})
}

/// [`create_scoped_artifact_dir`] with a step observer: `created_step` is called with
/// each directory right after this claim creates it. Production passes a no-op;
/// tests use it to act between two steps of one claim.
pub fn claim_scope(
    root: &std::path::Path,
    scope: &str,
    mut created_step: impl FnMut(&std::path::Path),
) -> Result<std::path::PathBuf, EmbedError> {
    if !root.exists() {
        std::fs::create_dir_all(root).map_err(|error| artifact_root_error(root, &error))?;
    }
    // Directories this call created. A failed claim never rolls back by
    // pathname: a pathname `rmdir` could follow a component substituted after
    // the claim, and a prefix may already be shared with another participant.
    // The refusal names what was recorded and left instead.
    let mut created: Vec<std::path::PathBuf> = Vec::new();
    let result = (|| -> Result<(), EmbedError> {
        let mut held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root)
            .map_err(|error| artifact_root_error(root, &error))?;
        let components: Vec<_> = std::path::Path::new(scope).components().collect();
        let leaf = components.len().saturating_sub(1);
        let mut prefix = root.to_path_buf();
        for (index, component) in components.into_iter().enumerate() {
            let std::path::Component::Normal(name) = component else {
                return Err(EmbedError::Unsupported {
                    what: "adaptive artifact scope".into(),
                    why: format!("{scope:?} is not a relative directory path"),
                });
            };
            let name = name.to_string_lossy();
            prefix.push(name.as_ref());
            held = if index == leaf {
                let directory = aiperf_core::fsio::artifact_file::create_private_directory_at(
                    &held,
                    name.as_ref(),
                )
                .map_err(|error| artifact_scope_error(&prefix, scope_error_kind(&error), &error))?;
                created.push(prefix.clone());
                created_step(&prefix);
                directory
            } else {
                match aiperf_core::fsio::artifact_file::open_directory_at(&held, name.as_ref()) {
                    Ok(directory) => directory,
                    Err(error)
                        if scope_error_kind(&error) == Some(std::io::ErrorKind::NotFound) =>
                    {
                        match aiperf_core::fsio::artifact_file::create_private_directory_at(
                            &held,
                            name.as_ref(),
                        ) {
                            Ok(directory) => {
                                created.push(prefix.clone());
                                created_step(&prefix);
                                directory
                            }
                            // A concurrent participant created the shared
                            // prefix first; join it instead of failing.
                            Err(error)
                                if scope_error_kind(&error)
                                    == Some(std::io::ErrorKind::AlreadyExists) =>
                            {
                                aiperf_core::fsio::artifact_file::open_directory_at(
                                    &held,
                                    name.as_ref(),
                                )
                                .map_err(|error| {
                                    artifact_scope_error(&prefix, scope_error_kind(&error), &error)
                                })?
                            }
                            Err(error) => {
                                return Err(artifact_scope_error(
                                    &prefix,
                                    scope_error_kind(&error),
                                    &error,
                                ));
                            }
                        }
                    }
                    Err(error) => {
                        return Err(artifact_scope_error(
                            &prefix,
                            scope_error_kind(&error),
                            &error,
                        ));
                    }
                }
            };
        }
        Ok(())
    })();
    match result {
        Ok(()) => Ok(root.join(scope)),
        Err(error) => Err(note_leftover_scope_dirs(error, &created)),
    }
}

/// Append the directories a failed claim created to its refusal.
///
/// The claim never rolls back by pathname. The listed directories were recorded
/// as created by this call and are left in place; a shared lineage prefix may
/// since have been joined by another participant, so the refusal does not claim
/// they are empty. The fsio create helper leaves its own just-created entry in
/// place when a later step of that one create fails — removing the name could
/// delete a concurrent empty-directory successor — and on Windows an entry it
/// created but failed to record can remain too, so the list is not a complete
/// inventory and an unrecorded leaf can make a later claim of that position
/// refuse.
pub fn note_leftover_scope_dirs(error: EmbedError, created: &[std::path::PathBuf]) -> EmbedError {
    if created.is_empty() {
        return error;
    }
    let left = created
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    match error {
        EmbedError::Unsupported { what, why } => EmbedError::Unsupported {
            what,
            why: format!(
                "{why}; no rollback by pathname; recorded as created by this call and \
                 left in place (they may now hold other participants' artifacts; inspect \
                 before removing): {left}"
            ),
        },
        other => other,
    }
}

/// The I/O kind an fsio error carries, when it wraps one.
pub fn scope_error_kind(error: &anyhow::Error) -> Option<std::io::ErrorKind> {
    error
        .downcast_ref::<std::io::Error>()
        .map(std::io::Error::kind)
}

/// Refusal for the authored `artifacts.dir` root itself, as opposed to a
/// participant's scope beneath it: a dangling or planted link at the root is
/// reported as the root, not as an occupied participant position.
pub fn artifact_root_error(root: &std::path::Path, cause: &dyn std::fmt::Display) -> EmbedError {
    EmbedError::Unsupported {
        what: "adaptive artifact scope".into(),
        why: format!(
            "artifacts.dir root {}: {cause}; artifacts.dir must be a writable directory \
             (created if missing), not a link",
            root.display()
        ),
    }
}

pub fn artifact_scope_error(
    path: &std::path::Path,
    kind: Option<std::io::ErrorKind>,
    cause: &dyn std::fmt::Display,
) -> EmbedError {
    let remedy = if kind == Some(std::io::ErrorKind::AlreadyExists) {
        if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            "a link occupies that participant position; artifacts.dir must not contain links"
        } else {
            "that participant position is already claimed; artifacts.dir must be unique per \
             preparation, and a preparation cannot be re-run into a directory it already used"
        }
    } else {
        "the participant directory could not be created; artifacts.dir must be writable \
         (it is created if missing) and contain no links"
    };
    EmbedError::Unsupported {
        what: "adaptive artifact scope".into(),
        why: format!("{}: {cause}; {remedy}", path.display()),
    }
}

/// The producer's summary is small metadata, never an unbounded dataset. A
/// refusal remains visible in AdaptiveOutcome instead of silently losing the
/// final setting. Diagnostics contain neither file contents nor host paths.
pub const MAX_ADAPTIVE_SUMMARY_BYTES: u64 = 1024 * 1024;

pub fn read_adaptive_summary(
    root: &std::path::Path,
    scope: Option<&str>,
    phase: &str,
) -> Result<serde_json::Value, &'static str> {
    if !root.is_absolute() {
        return Err("summary_directory_not_absolute");
    }
    // Label a linked phase directory explicitly; the descriptor walk below is
    // the authoritative refusal and never follows it.
    let phase_path = root
        .join(scope.unwrap_or_default())
        .join("phases")
        .join(phase);
    if std::fs::symlink_metadata(&phase_path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err("summary_symlink_refused");
    }
    // Retain the operator-selected root and walk every derived component —
    // the participant scope first, then the phase directory — relative to held
    // descriptors. The root itself is opened without following its final entry,
    // so a link planted at any scope component cannot redirect the read.
    let mut held = aiperf_core::fsio::artifact_file::open_directory_no_follow_read(root)
        .map_err(|_| "summary_read_failed")?;
    if let Some(scope) = scope {
        for component in std::path::Path::new(scope).components() {
            let std::path::Component::Normal(name) = component else {
                return Err("summary_path_invalid");
            };
            held = aiperf_core::fsio::artifact_file::open_directory_at_read(&held, name)
                .map_err(|_| "summary_read_failed")?;
        }
    }
    let relative = aiperf_core::model::metrics::phase_export_dir(std::path::Path::new(""), phase)
        .map_err(|_| "summary_path_invalid")?;
    for component in relative.components() {
        let std::path::Component::Normal(name) = component else {
            return Err("summary_path_invalid");
        };
        held = aiperf_core::fsio::artifact_file::open_directory_at_read(&held, name)
            .map_err(|_| "summary_read_failed")?;
    }
    let file = aiperf_core::fsio::artifact_file::open_regular_file_at(
        &held,
        "adaptive_scale_summary.json",
    )
    .map_err(|_| "summary_read_failed")?;
    let bytes =
        aiperf_core::fsio::artifact_file::read_open_file_bounded(file, MAX_ADAPTIVE_SUMMARY_BYTES)
            .map_err(|error| match error {
                aiperf_core::fsio::artifact_file::BoundedReadError::TooLarge { .. } => {
                    "summary_too_large"
                }
                _ => "summary_read_failed",
            })?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| "summary_invalid")?;
    if value["status"].as_str().is_none()
        || value["control_variable"].as_str().is_none()
        || value["control_value"]
            .as_f64()
            .is_none_or(|number| !number.is_finite())
    {
        return Err("summary_invalid");
    }
    Ok(value)
}

#[cfg(test)]
mod artifact_spelling_tests {
    #[test]
    fn completion_reasons_keep_the_published_artifact_spellings() {
        use crate::timing::PhaseCompletionReason::*;
        for (reason, expected) in [
            (Completed, "Completed"),
            (GraceTimeout, "GraceTimeout"),
            (Cancelled, "Cancelled"),
            (ForceCompleted, "ForceCompleted"),
            (Failed, "Failed"),
        ] {
            assert_eq!(super::completion_reason(reason), expected);
        }
    }
}
