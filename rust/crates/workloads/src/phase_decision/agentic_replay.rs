// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX agentic-replay timing mode — the canonical INSTANCE scheduler port of
//! Python's `AgenticReplayStrategy`.
//!
//! A scheduled-runtime [`Workload`] over the canonical full-length WEKA source
//! dataset: one canonical conversation per original loader id, never sliced or
//! suffixed. Static tree facts come from
//! [`crate::scheduling::agentic_tree::TreeSpec`] (original unsliced indices, branch objects,
//! all observed joins, full recorded intervals) and the per-lane initial
//! [`crate::agentx::trajectory_snapshot::LaneSnapshot`] carried by
//! [`crate::scheduling::agentic_tree::AgenticLanePlan`].
//!
//! Each lane realizes a [`TreeInstance`](instance::TreeInstance): a fresh UUID4
//! root (retained synthetically even for a rootless tree) and a UUID4 per live
//! member occurrence, one minted cache-bust marker digest bound as a session
//! scalar BEFORE any body is built, and original-index cursors. The instance
//! identity graph, marker, and replay origin persist across the
//! warmup→profiling boundary through the pure
//! [`crate::agentx::handoff::WarmupHandoff`] DTO — never request bodies,
//! backends, or timers.
//!
//! Module map: [`instance`] (realized tree state + DTO projection),
//! [`drive`] (per-phase dispatch: replay gate, joins, spawn/fork, recycle,
//! quota), [`phase`] (primer pass, accelerated pressure, profiling resume).

pub mod drive;
pub mod instance;
pub mod ledger;
pub mod phase;

#[cfg(test)]
#[path = "agentic_replay/clock_purity_tests.rs"]
mod clock_purity_tests;

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;

use crate::agentx::handoff::WarmupHandoff;
use crate::multiturn::ConversationSource;
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use {crate::scheduling::agentic_tree::AgenticLanePlan, crate::scheduling::agentic_tree::TreeSpec};
use {crate::scheduling::scheduled::ScheduledRuntime, crate::scheduling::scheduled::Workload};

/// Nanoseconds per millisecond.
pub const NS_PER_MS: f64 = 1_000_000.0;
/// Nanoseconds per second, for the idle-cap summary's seconds rendering.
const NS_PER_SECOND: f64 = 1_000_000_000.0;
/// Lead the real-clock scheduling pass by this much so `schedule_at_ns` targets
/// stay in the future while the O(n) pass runs (mirrors fixed_schedule).
pub const SCHEDULE_START_LEAD_NS: i64 = 25_000_000;
/// Scheduler group containing every AgentX replay dispatch timer in a phase.
pub const SYSTEM_IDLE_GROUP: &str = "agentx-system-idle";

/// Which phase an [`AgenticReplayWorkload`] instance drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgenticPhase {
    /// Dispatch each mid-flight member's snapshot primer (turn `next-1`) to
    /// prime server KV, then optionally run accelerated cache pressure.
    Warmup,
    /// Resume each lane at its original cursor and replay at recorded offsets.
    Profiling,
}

/// Configuration for one agentic-replay phase instance (from the authored
/// [`PhaseSpec::AgenticReplay`](aiperf_core::protocol::protocol_dto::PhaseSpec) + run identity).
#[derive(Debug, Clone)]
pub struct AgenticReplayConfig {
    /// Which phase this instance drives.
    pub phase: AgenticPhase,
    /// Global system-idle cap in ms; shifts pending replay issuance without
    /// rewriting trace timing, and caps warmup primer leads (the only cap
    /// primers honor).
    pub system_idle_gap_cap_ms: Option<f64>,
    /// Anchor phase-start bursts at the earliest post-t\\* request instead of
    /// the phase-wide minimum dispatchable offset.
    pub burst_phase_starts: bool,
    /// The run's benchmark id (cache-bust digest input).
    pub benchmark_id: String,
    /// Cache-bust placement.
    pub cache_bust_target: CacheBustTarget,
    /// Canonical tree specs: full original indices, branch objects, joins, and
    /// recorded intervals for every tree in the dataset.
    pub trees: Rc<Vec<TreeSpec>>,
    /// Authored live session-tree lane count (`--concurrency`).
    pub concurrency: usize,
    /// Canonical concurrency-lane plan: one original-index
    /// [`crate::agentx::trajectory_snapshot::LaneSnapshot`] per lane plus the
    /// shared roots-only recycle sampler position.
    pub lanes: Arc<AgenticLanePlan>,
    /// Accelerated cache-warmup duration in seconds
    /// (`--agentic-cache-warmup-duration`). `None` leaves the warmup phase as
    /// the standard snapshot primer; a later stage consumes this to drive the
    /// accelerated substage. Absent on the PROFILING instance.
    pub cache_warmup_duration_s: Option<f64>,
    /// Additional post-primer turns admitted on each warmup lane
    /// (`--warmup-requests-per-lane`), stable per lane across members and
    /// recycles; mutually exclusive with the duration form.
    pub warmup_requests_per_lane: Option<u32>,
    /// Per-turn `max_tokens` override for the accelerated cache-warmup
    /// substage (`Some(1)` on the WARMUP instance when pressure runs),
    /// applied via [`crate::multiturn::TurnBuildOptions`] before body
    /// emission — never by mutating a built body.
    pub max_tokens_override: Option<u32>,
    /// Cross-phase pure-logical handoff carrier. The WARMUP instance publishes
    /// the lane instances' logical state here at its boundary; the PROFILING
    /// instance resumes from it. An empty carrier on PROFILING means no warmup
    /// phase ran: profiling realizes the initial snapshots directly.
    pub warmup_handoff: WarmupHandoffCarrier,
    /// Per-tree runtime idle cap in seconds (Python `root_idle_gap_cap_seconds`).
    /// Profiling dispatch uses it; warmup never does.
    pub root_idle_gap_cap_seconds: Option<f64>,
}

/// Cross-phase carrier for the pure logical warmup handoff. The agentic run
/// assembly creates one unconditionally for every agentic run and stores it
/// type-erased on the prepared dataset so both agentic phase instances share
/// it; it is written and read only at phase boundaries on the single
/// centralized coordinator, never on a per-request/token path.
pub type WarmupHandoffCarrier = Arc<Mutex<Option<WarmupHandoff>>>;

/// The override requested by an accelerated agentic warmup stage.
///
/// InferenceX's pinned `agentx-harness` 1.0.14 uses `_WARMUP_MAX_TOKENS=1`.
/// Other stages request no accelerated override; baseline primer construction
/// independently applies the warmup cap through [`agentic_output_token_limit`].
pub fn agentic_max_tokens_override(
    phase: &aiperf_core::protocol::protocol_dto::PhaseSpec,
) -> Option<u32> {
    let common = phase.common();
    (common.semantic_role() == aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup
        && (common.agentic_cache_warmup_duration.is_some()
            || common.warmup_requests_per_lane.is_some()))
    .then_some(1)
}

/// The output-token cap every turn of an agentic phase is built under.
///
/// Warmup baseline primers and accelerated pressure both emit the warmup
/// representation with the one-token cap (oracle `_WARMUP_MAX_TOKENS`), unless
/// an override applies; profiling keeps recorded caps. The single-process
/// driver and a worker group rebuilding controller-scheduled agentic nodes both
/// derive the cap here, so the two can never disagree about a turn's body.
pub fn agentic_output_token_limit(
    phase: AgenticPhase,
    max_tokens_override: Option<u32>,
) -> Option<std::num::NonZeroU32> {
    match phase {
        AgenticPhase::Warmup => max_tokens_override
            .and_then(std::num::NonZeroU32::new)
            .or(std::num::NonZeroU32::new(1)),
        AgenticPhase::Profiling => None,
    }
}

/// The agentic role an authored phase runs under.
pub fn agentic_phase_role(phase: &aiperf_core::protocol::protocol_dto::PhaseSpec) -> AgenticPhase {
    match phase.common().semantic_role() {
        aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup => AgenticPhase::Warmup,
        aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Profiling => AgenticPhase::Profiling,
    }
}

/// Construct a fresh, empty typed warmup-handoff carrier.
pub fn new_warmup_handoff_carrier() -> WarmupHandoffCarrier {
    Arc::new(Mutex::new(None))
}

/// Whether publication can omit the carrier without losing a live handoff.
/// Unknown, occupied, poisoned or currently borrowed carriers fail closed.
/// A restored trajectory corpus creates a fresh typed carrier before any phase runs.
#[must_use]
pub fn warmup_handoff_is_sealable(
    any: &crate::scheduling::agentic_tree::WarmupHandoffCarrierAny,
) -> bool {
    if any.is::<()>() {
        return true;
    }
    downcast_warmup_handoff_carrier(any)
        .is_some_and(|carrier| carrier.try_lock().is_ok_and(|handoff| handoff.is_none()))
}

/// Downcast a type-erased [`WarmupHandoffCarrierAny`](crate::scheduling::agentic_tree::WarmupHandoffCarrierAny)
/// to the typed carrier, or `None` for the empty non-agentic carrier.
pub fn downcast_warmup_handoff_carrier(
    any: &crate::scheduling::agentic_tree::WarmupHandoffCarrierAny,
) -> Option<WarmupHandoffCarrier> {
    any.clone().downcast::<Mutex<Option<WarmupHandoff>>>().ok()
}

/// Consume the warmup handoff once without holding its lock during resume.
pub fn take_profiling_warmup_handoff(carrier: &WarmupHandoffCarrier) -> Option<WarmupHandoff> {
    carrier.lock().ok().and_then(|mut handoff| handoff.take())
}

/// The state behind the phase-wide AgentX request-idle watchdog.
struct SystemIdleGate {
    arrived: HashSet<uuid::Uuid>,
    idle_started_ns: Option<i64>,
    generation: u64,
}

/// Issuer activity tracker for the phase-wide AgentX idle cap.
///
/// Accepted issues and their returned credits bracket activity independently of
/// transport measurement observers. The runtime binding lasts only for execution.
pub struct SystemIdleObserver {
    cap_ns: i64,
    /// The configured cap in seconds, kept exactly for the phase summary's
    /// `limit={cap:g}s` rendering.
    cap_seconds: f64,
    gate: RefCell<SystemIdleGate>,
    runtime: RefCell<Option<Rc<ScheduledRuntime>>>,
    binding_generation: Cell<u64>,
    /// Positive common shifts applied by the cap (oracle
    /// `_system_idle_jump_count`); each shift counts once, not once per timer.
    jumps: Cell<u64>,
    /// Total time the cap skipped (oracle `_system_idle_seconds_skipped`).
    skipped_ns: Cell<i64>,
    /// The phase summary is emitted once, on the normal or abort teardown path.
    summary_logged: Cell<bool>,
    self_ref: std::rc::Weak<SystemIdleObserver>,
}

impl SystemIdleObserver {
    fn new(cap_ms: f64) -> Rc<Self> {
        Rc::new_cyclic(|self_ref| Self {
            cap_ns: (cap_ms * NS_PER_MS).max(0.0) as i64,
            cap_seconds: cap_ms / 1_000.0,
            gate: RefCell::new(SystemIdleGate {
                arrived: HashSet::new(),
                idle_started_ns: None,
                generation: 0,
            }),
            runtime: RefCell::new(None),
            binding_generation: Cell::new(0),
            jumps: Cell::new(0),
            skipped_ns: Cell::new(0),
            summary_logged: Cell::new(false),
            self_ref: self_ref.clone(),
        })
    }

    /// The configured cap in nanoseconds. A saturating cast pins this at
    /// `i64::MAX`, which the watchdog uses to tell an unreachable cap apart.
    pub fn cap_ns(&self) -> i64 {
        self.cap_ns
    }

    fn bind_runtime(self: &Rc<Self>, runtime: Rc<ScheduledRuntime>) -> SystemIdleBinding {
        self.clear_binding();
        *self.runtime.borrow_mut() = Some(runtime.clone());
        let generation = self.binding_generation.get();
        let observer = Rc::downgrade(self);
        runtime
            .scheduler()
            .set_drain_observer(Some(Rc::new(move || {
                if let Some(observer) = observer.upgrade()
                    && observer.binding_generation.get() == generation
                {
                    observer.enforce();
                }
            })));
        self.enforce();
        SystemIdleBinding(self.clone(), generation)
    }

    fn clear_binding(&self) {
        self.binding_generation
            .set(self.binding_generation.get().wrapping_add(1));
        let runtime = self.runtime.borrow_mut().take();
        if let Some(runtime) = runtime {
            runtime.scheduler().set_drain_observer(None);
        }
        let mut gate = self.gate.borrow_mut();
        gate.arrived.clear();
        gate.idle_started_ns = None;
        gate.generation = gate.generation.wrapping_add(1);
    }

    fn enforce(&self) {
        let Some(runtime) = self.runtime.borrow().clone() else {
            return;
        };
        let (target_ns, generation) = {
            let now_ns = runtime.now_ns();
            let mut gate = self.gate.borrow_mut();
            if !gate.arrived.is_empty() {
                gate.idle_started_ns = None;
                return;
            }
            let idle_started_ns = *gate.idle_started_ns.get_or_insert(now_ns);
            let target_ns = idle_started_ns.saturating_add(self.cap_ns);
            gate.generation = gate.generation.wrapping_add(1);
            (target_ns, gate.generation)
        };
        let Some(observer) = self.self_ref.upgrade() else {
            return;
        };
        let runtime_for_cap = runtime.clone();
        // Observer timer: deliberately UNCOUNTED for the drain barrier, so a
        // phase with no pending work never waits out the full idle cap.
        runtime.scheduler().schedule_observer_at_ns(
            target_ns,
            Box::pin(async move {
                let can_advance = {
                    let gate = observer.gate.borrow();
                    gate.generation == generation && gate.arrived.is_empty()
                };
                if !can_advance {
                    return;
                }
                let shifted = runtime_for_cap
                    .scheduler()
                    .cap_pending_delay_for_group(SYSTEM_IDLE_GROUP, 0);
                if shifted > 0 {
                    observer.record_shift(shifted);
                    aiperf_core::oracle_log!(
                        aiperf_core::model::report::oracle_log::phase::SystemIdleCapAdvanced {
                            shifted_s: shifted as f64 / NS_PER_SECOND,
                        }
                    );
                }
            }),
        );
    }
}

struct SystemIdleBinding(Rc<SystemIdleObserver>, u64);

impl Drop for SystemIdleBinding {
    fn drop(&mut self) {
        if self.0.binding_generation.get() == self.1 {
            // Phase teardown, normal or aborting: the oracle emits its summary
            // from `cleanup_on_abort`, which both paths reach.
            self.0.emit_summary();
            self.0.clear_binding();
        }
    }
}

impl SystemIdleObserver {
    /// Count one positive common shift. The scheduler returns the single
    /// positive shift shared by every timed pending callback, so this is one
    /// jump and one skipped interval per cap application, not per timer.
    fn record_shift(&self, shifted_ns: i64) {
        self.jumps.set(self.jumps.get().saturating_add(1));
        self.skipped_ns
            .set(self.skipped_ns.get().saturating_add(shifted_ns));
    }

    /// The oracle's once-per-phase INFO summary event. Its `Display` owns the
    /// `:g`/`{:.3f}` spellings, so the emitter carries values only.
    fn summary_event(&self) -> aiperf_core::model::report::oracle_log::phase::SystemIdleCapSummary {
        aiperf_core::model::report::oracle_log::phase::SystemIdleCapSummary {
            limit_s: self.cap_seconds,
            jumps: self.jumps.get(),
            skipped_s: self.skipped_ns.get() as f64 / NS_PER_SECOND,
        }
    }

    /// Emit the phase summary at most once. A configured cap always emits,
    /// including the zero-jump control case.
    fn emit_summary(&self) {
        if self.summary_logged.replace(true) {
            return;
        }
        aiperf_core::oracle_log!(self.summary_event());
    }

    fn request_issued(&self, uuid: uuid::Uuid) {
        if self.runtime.borrow().is_none() {
            return;
        }
        let was_empty = {
            let mut gate = self.gate.borrow_mut();
            let was_empty = gate.arrived.is_empty();
            if gate.arrived.insert(uuid) {
                gate.idle_started_ns = None;
                gate.generation = gate.generation.wrapping_add(1);
            }
            was_empty
        };
        if was_empty {
            self.enforce();
        }
    }

    fn request_returned(&self, uuid: uuid::Uuid) {
        let became_idle = {
            let mut gate = self.gate.borrow_mut();
            gate.arrived.remove(&uuid) && gate.arrived.is_empty()
        };
        if became_idle {
            self.enforce();
        }
    }
}

enum ProfilingPreparation {
    Pending,
    Ready(phase::PreparedProfiling),
    Failed(String),
    Consumed,
}

/// The agentic-replay workload: drives one phase's canonical instance schedule
/// over a [`ConversationSource`] of full reconstructed WEKA trajectories.
pub struct AgenticReplayWorkload {
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    config: AgenticReplayConfig,
    system_idle_observer: Option<Rc<SystemIdleObserver>>,
    /// The phase's live branch ledger, installed when its execute runs (the
    /// phase owns the counts; the carrier snapshots them after the drain).
    branch_ledger: phase::LedgerSlot,
    /// Runner-owned custody survives aborting execute at a profiling cutoff.
    /// Warmup keeps its distinct handoff path and never uses cutoff settlement.
    profiling_driver: RefCell<Option<Rc<drive::Driver>>>,
    profiling_preparation: RefCell<ProfilingPreparation>,
    /// The DAG-scoped fail-fast opt-in, resolved once when the workload is
    /// built so every driver of the phase shares one policy.
    fail_fast: bool,
    /// Run-global draw base for an authored full pass, installed before setup.
    full_pass: Option<u64>,
}

impl AgenticReplayWorkload {
    /// Whether the profiling phase's initial dispatch-frontier arming loop has
    /// completed (false before the phase installs its driver). Ordering tests
    /// must read this latch rather than observing the "Profiling dispatch
    /// frontier armed" log event: the latch is set by the driver itself, so it
    /// does not depend on tracing delivery at all.
    pub fn profiling_frontier_armed(&self) -> bool {
        self.profiling_driver
            .borrow()
            .as_ref()
            .is_some_and(|driver| driver.frontier_armed())
    }

    /// Build the workload over a reconstructed-trajectory conversation source.
    ///
    /// Fails when `AIPERF_DAG_FAIL_FAST` holds an unrecognized value, before
    /// any phase runs.
    pub fn new(source: Box<dyn ConversationSource>, config: AgenticReplayConfig) -> Result<Self> {
        let fail_fast = drive::dag_fail_fast_from_env()?;
        if config.phase == AgenticPhase::Profiling
            && config.system_idle_gap_cap_ms.is_none()
            && let Some(cap) = config.root_idle_gap_cap_seconds
        {
            tracing::warn!(
                trace_idle_gap_cap_seconds = cap,
                "Dataset trace_idle_gap_cap_seconds is set without profiling system_idle_gap_cap_seconds. Per-trace replay gaps are bounded, but aggregate benchmark idleness remains unbounded."
            );
        }
        let system_idle_observer = config
            .system_idle_gap_cap_ms
            .filter(|cap| cap.is_finite() && *cap >= 0.0)
            .map(SystemIdleObserver::new);
        Ok(Self {
            source: Rc::new(RefCell::new(source)),
            config,
            system_idle_observer,
            branch_ledger: Rc::new(RefCell::new(None)),
            profiling_driver: RefCell::new(None),
            profiling_preparation: RefCell::new(ProfilingPreparation::Pending),
            fail_fast,
            full_pass: None,
        })
    }
}

#[async_trait(?Send)]
impl Workload for AgenticReplayWorkload {
    fn name(&self) -> &'static str {
        "agentic_replay"
    }

    async fn setup(&self) -> Result<()> {
        if self.config.phase != AgenticPhase::Profiling {
            return Ok(());
        }
        let mut preparation = self.profiling_preparation.borrow_mut();
        if matches!(*preparation, ProfilingPreparation::Pending) {
            *preparation = match phase::prepare_profiling_with_full_pass(
                &self.config,
                instance::source_identity_scope(self.source.borrow().as_ref(), self.config.phase)?,
                self.full_pass,
            ) {
                Ok(prepared) => ProfilingPreparation::Ready(prepared),
                Err(error) => ProfilingPreparation::Failed(format!("{error:#}")),
            };
        }
        match &*preparation {
            ProfilingPreparation::Failed(error) => Err(anyhow::anyhow!(error.clone())),
            _ => Ok(()),
        }
    }

    fn set_full_pass(&mut self, _phase_draw_base: u64) {
        // AgenticReplay has its own lane-plan sampler domain. The scheduled
        // phase base mixes request ordinals with root attempts and is not a
        // valid full-pass base here; initial and inherited agentic draws are
        // the sole cursor authority.
        self.full_pass = Some(0);
    }

    fn session_stats_contract(&self) -> crate::timing::phase::SessionStatsContract {
        crate::timing::phase::SessionStatsContract::RootCredits
    }

    /// Every admitted tree turn carries the actual native issuer Clock tick.
    fn has_credit_timestamps(&self) -> bool {
        true
    }

    /// The phase's real branch-ledger snapshot (oracle `BranchStats`), present
    /// for every agentic phase once its execute has installed the ledger —
    /// including an all-real-zeros snapshot for a branchless run.
    fn branch_stats_snapshot(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::BranchStats> {
        self.branch_ledger
            .borrow()
            .as_ref()
            .map(|ledger| ledger.borrow().snapshot())
    }

    fn on_sending_complete(&self) {
        let driver = self.profiling_driver.borrow().clone();
        if let Some(driver) = driver {
            // Exact pending-dispatch/gate events, not a sweep of live children.
            // Keep callback eligibility open throughout grace/credit drain.
            driver.settle_cutoff();
            driver.retire_stopped_owners();
        }
    }

    fn on_phase_complete(&self) {
        if let Some(driver) = self.profiling_driver.borrow_mut().take() {
            // Idempotent backstop for work parked by callbacks during grace.
            driver.finalize_cutoff();
            driver.complete_phase();
            driver.close_leases();
        }
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        let _idle_binding = self
            .system_idle_observer
            .as_ref()
            .map(|observer| observer.bind_runtime(runtime.clone()));
        let source = self.source.clone();
        match self.config.phase {
            AgenticPhase::Warmup => {
                phase::execute_warmup_with_full_pass(
                    runtime,
                    source,
                    &self.config,
                    self.system_idle_observer.clone(),
                    &self.branch_ledger,
                    self.fail_fast,
                    self.full_pass,
                )
                .await
            }
            AgenticPhase::Profiling => {
                // Standalone workload callers also honor the one-shot setup;
                // the phase runner has already completed it before its clock.
                self.setup().await?;
                let preparation = self
                    .profiling_preparation
                    .replace(ProfilingPreparation::Consumed);
                let ProfilingPreparation::Ready(prepared) = preparation else {
                    anyhow::bail!("profiling preparation was already consumed");
                };
                phase::execute_profiling(
                    runtime,
                    source,
                    &self.config,
                    self.system_idle_observer.clone(),
                    &self.branch_ledger,
                    &self.profiling_driver,
                    prepared,
                    self.fail_fast,
                )
                .await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accelerated_override_is_one_token_only_during_warmup() {
        use aiperf_core::protocol::protocol_dto::{PhaseCommonSpec, PhaseSpec};

        let common: PhaseCommonSpec = serde_json::from_value(serde_json::json!({
            "name": "warmup",
            "exclude_from_results": true
        }))
        .unwrap();
        let mut phase = PhaseSpec::Concurrency {
            common,
            concurrency: 4,
        };
        assert_eq!(agentic_max_tokens_override(&phase), None);
        phase.common_mut().warmup_requests_per_lane = Some(1);
        assert_eq!(agentic_max_tokens_override(&phase), Some(1));
        phase.common_mut().warmup_requests_per_lane = None;
        phase.common_mut().agentic_cache_warmup_duration = Some(0.1);
        assert_eq!(agentic_max_tokens_override(&phase), Some(1));
        phase.common_mut().name = "profiling".into();
        assert_eq!(agentic_max_tokens_override(&phase), None);
    }

    #[test]
    fn release_pinned_warmup_is_one_token_and_profiling_keeps_authored_caps() {
        for limit in [None, Some(0), Some(1)] {
            assert_eq!(
                agentic_output_token_limit(AgenticPhase::Warmup, limit)
                    .map(std::num::NonZeroU32::get),
                Some(1)
            );
            assert_eq!(
                agentic_output_token_limit(AgenticPhase::Profiling, limit),
                None
            );
        }
        assert_eq!(
            agentic_output_token_limit(AgenticPhase::Warmup, Some(7))
                .map(std::num::NonZeroU32::get),
            Some(7),
            "an explicit prepared phase override remains authoritative"
        );
    }

    #[test]
    fn profiling_handoff_take_releases_lock_and_cannot_reuse_frontier() {
        let carrier = new_warmup_handoff_carrier();
        let handoff = WarmupHandoff::default();
        *carrier.lock().unwrap() = Some(handoff.clone());

        assert_eq!(take_profiling_warmup_handoff(&carrier), Some(handoff));
        assert!(carrier.try_lock().is_ok());
        assert_eq!(take_profiling_warmup_handoff(&carrier), None);
    }

    #[test]
    fn idle_summary_formats_limit_and_skipped_like_the_oracle() {
        let observer = SystemIdleObserver::new(500.0);
        observer.record_shift(1_500_000_000);
        observer.record_shift(1_500_000_000);
        assert_eq!(
            observer.summary_event().to_string(),
            "Global system-idle cap summary: limit=0.5s, jumps=2, skipped=3.000s"
        );

        // A configured cap with zero jumps still emits, with `:g` trimming an
        // integral limit's trailing zeros.
        let control = SystemIdleObserver::new(10_000.0);
        assert_eq!(
            control.summary_event().to_string(),
            "Global system-idle cap summary: limit=10s, jumps=0, skipped=0.000s"
        );
    }

    #[test]
    fn idle_summary_emits_once_across_repeated_teardown() {
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        struct CaptureWriter(Arc<Mutex<Vec<u8>>>);
        impl Write for CaptureWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let bytes = Arc::new(Mutex::new(Vec::new()));
        let writer_bytes = bytes.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .without_time()
            .with_ansi(false)
            .with_writer(move || CaptureWriter(writer_bytes.clone()))
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let observer = SystemIdleObserver::new(250.0);
            observer.record_shift(250_000_000);
            observer.emit_summary();
            observer.emit_summary();
        });

        let captured = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        assert_eq!(
            captured.matches("Global system-idle cap summary:").count(),
            1,
            "summary must be emitted exactly once: {captured}"
        );
        assert!(
            captured.contains("limit=0.25s, jumps=1, skipped=0.250s"),
            "{captured}"
        );
    }
}
