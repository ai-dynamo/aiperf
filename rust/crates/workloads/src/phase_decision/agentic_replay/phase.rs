// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase orchestration for the canonical AgentX instance scheduler: the
//! baseline primer pass, the accelerated cache-pressure substage, and the
//! profiling resume.
//!
//! WARMUP runs the mandatory snapshot primers first — turn `next-1` of every
//! mid-flight member, built with warmup options and `max_tokens=1` BEFORE body
//! emission, quota-free and nonterminal, aligned GLOBALLY by `max_lead - lead`
//! with only the SYSTEM idle cap applied to leads (oracle `_execute_warmup`)
//! — and waits for every primer to return before
//! any pressure starts (`_start_accelerated_warmup` runs off the completed
//! baseline barrier, 1526-1538). Pressure then replays the live lanes at zero
//! idle with per-lane quotas until the budget or the duration timer drains the
//! DAG, and the phase publishes the pure logical handoff.
//!
//! PROFILING resumes every lane at its true original cursor under the SAME
//! instance identity graph, marker digest, and replay origin, anchoring the
//! phase at the minimum dispatchable offset (per-lane minimum under
//! `--burst-phase-starts`), with waiting parents' join deadlines sharing that
//! anchor (oracle `_profiling_phase_t0_offset_ms` / `_dispatch_snapshot_for_profiling`,
//! 1387-1400/1735-1761).

#[cfg(test)]
#[path = "phase/gate_setup_tests.rs"]
mod gate_setup_tests;

#[cfg(test)]
#[path = "phase/gate_refill_tests.rs"]
mod gate_refill_tests;

use std::collections::HashMap;
use std::rc::Rc;

use anyhow::Result;

use crate::agentx::trajectory_source::warmup_dispatch_offsets_ms;
use crate::timing::scheduler::LocalTaskScheduler;
use {crate::agentx::handoff::WarmupHandoffMode, crate::agentx::handoff::finish_accelerated};

use crate::multiturn::ConversationSource;
use crate::scheduling::agentic_tree::AgenticTreeError;
use crate::scheduling::scheduled::ScheduledRuntime;
use crate::scheduling::scheduled::tree_owner::TreeOwnerAdmissionError;

use crate::agentx::replay_gate::ReplayGate;

use crate::phase_decision::agentic_replay::ledger::AgenticBranchLedger;
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::AgenticReplayConfig,
    crate::phase_decision::agentic_replay::NS_PER_MS,
    crate::phase_decision::agentic_replay::SCHEDULE_START_LEAD_NS,
};
use {
    crate::phase_decision::agentic_replay::drive::DriveConfig,
    crate::phase_decision::agentic_replay::drive::Driver,
    crate::phase_decision::agentic_replay::drive::PreparedInitialMember,
    crate::phase_decision::agentic_replay::drive::ReplayPredecessors,
    crate::phase_decision::agentic_replay::drive::prepare_predecessors,
    crate::phase_decision::agentic_replay::drive::prepare_replay_gate,
    crate::phase_decision::agentic_replay::drive::seed_replay_root,
};
use {
    crate::phase_decision::agentic_replay::instance::FirstDisposition,
    crate::phase_decision::agentic_replay::instance::InstanceBook,
    crate::phase_decision::agentic_replay::instance::MemberState,
    crate::phase_decision::agentic_replay::instance::RegistrationOrigin,
    crate::phase_decision::agentic_replay::instance::TreeShape,
};

/// The per-phase branch ledger handle shared by the phase's drivers (the
/// primer and pressure passes share one ledger — the oracle's orchestrator
/// persists across a phase's passes).
pub type SharedLedger = Rc<std::cell::RefCell<AgenticBranchLedger>>;

/// The workload-held slot for the phase's live ledger (the phase stores it at
/// start; the carrier snapshots it after the drain barrier).
pub type LedgerSlot = Rc<std::cell::RefCell<Option<SharedLedger>>>;

#[cfg(test)]
#[derive(Debug, Clone)]
pub(super) struct PressureProbeMember {
    pub(super) lane: usize,
    pub(super) occurrence: usize,
    pub(super) conversation_id: String,
    pub(super) turn_index: usize,
    pub(super) root_id: String,
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(super) struct PressureOrderProbe {
    pub(super) members: Vec<PressureProbeMember>,
    pub(super) submitted: Vec<PressureProbeMember>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum InitialIdleOrderEvent {
    Observe(String),
    Yield(usize),
}

#[cfg(test)]
std::thread_local! {
    pub(super) static PRESSURE_ORDER_PROBE: std::cell::RefCell<Option<PressureOrderProbe>> = const { std::cell::RefCell::new(None) };
    pub(super) static INITIAL_IDLE_ORDER_PROBE: std::cell::RefCell<Option<Vec<InitialIdleOrderEvent>>> = const { std::cell::RefCell::new(None) };
}

/// Register the phase's inherited live members once (oracle `seed_snapshot`
/// counting): each live non-root occurrence is a spawned child, and each
/// member whose cursor sits at an unsatisfied join is a suspended parent
/// (counted once per (instance root, occurrence, turn)).
pub(super) fn register_phase_members(
    book: &std::cell::RefCell<InstanceBook>,
    shapes: &[TreeShape],
    ledger: &SharedLedger,
) {
    let mut book = book.borrow_mut();
    let mut ledger = ledger.borrow_mut();
    for instance in &mut book.lanes {
        let Some(instance) = instance.as_mut() else {
            continue;
        };
        let shape = &shapes[instance.shape_index];
        for occurrence in 0..instance.members.len() {
            let member = &mut instance.members[occurrence];
            // Registration-stage reset: the phase's replay stage starts clean
            // (a prior stage's primer wire activity is not a replay dispatch,
            // and a carried member re-registers at this stage's seed).
            member.first_disposition = FirstDisposition::Pending;
            member.origin = RegistrationOrigin::Seeded;
            member.built_any = false;
            member.pending_dispatch = false;
            // Child REGISTRATION is only for non-root occurrences; the
            // suspension count applies to any member waiting at a join —
            // including the root (a waiting root is a suspended parent).
            if member.occurrence != 0 && member.state == MemberState::Live {
                ledger.register_child();
            }
            if let Some(join) = instance.waiting_join(shape, occurrence) {
                ledger.parent_suspended(instance.root_uuid(), occurrence, join.turn_index);
            }
        }
    }
}

/// Build the static tree shapes for the run's canonical specs.
pub fn build_shapes(
    trees: &[crate::scheduling::agentic_tree::TreeSpec],
) -> Result<(Vec<TreeShape>, HashMap<String, usize>), AgenticTreeError> {
    let mut shapes = Vec::with_capacity(trees.len());
    let mut by_root = HashMap::with_capacity(trees.len());
    for spec in trees {
        by_root.insert(spec.root.clone(), shapes.len());
        shapes.push(TreeShape::build(spec)?);
    }
    Ok((shapes, by_root))
}

/// The build options every turn of a phase is materialized under.
fn phase_build_options(
    config: &AgenticReplayConfig,
) -> aiperf_core::dispatch::turn::TurnBuildOptions<'static> {
    let warmup = config.phase == AgenticPhase::Warmup;
    aiperf_core::dispatch::turn::TurnBuildOptions {
        phase: if warmup {
            aiperf_core::model::exchange::credit::CreditPhase::Warmup
        } else {
            aiperf_core::model::exchange::credit::CreditPhase::Profiling
        },
        output_token_limit: super::agentic_output_token_limit(
            config.phase,
            config.max_tokens_override,
        ),
        ..Default::default()
    }
}

/// WARMUP: realize (or reuse) the lane instances, run the mandatory primer
/// pass behind its global-alignment barrier, optionally run the accelerated
/// pressure substage, then publish the pure logical handoff.
#[cfg(test)]
pub(super) async fn execute_warmup(
    runtime: Rc<ScheduledRuntime>,
    source: Rc<std::cell::RefCell<Box<dyn ConversationSource>>>,
    config: &AgenticReplayConfig,
    system_idle: Option<Rc<super::SystemIdleObserver>>,
    ledger_slot: &LedgerSlot,
    fail_fast: bool,
) -> Result<()> {
    execute_warmup_with_full_pass(
        runtime,
        source,
        config,
        system_idle,
        ledger_slot,
        fail_fast,
        None,
    )
    .await
}

/// Execute warmup with an optional global full-pass cursor for `sessions: all`.
pub(super) async fn execute_warmup_with_full_pass(
    runtime: Rc<ScheduledRuntime>,
    source: Rc<std::cell::RefCell<Box<dyn ConversationSource>>>,
    config: &AgenticReplayConfig,
    system_idle: Option<Rc<super::SystemIdleObserver>>,
    ledger_slot: &LedgerSlot,
    fail_fast: bool,
    full_pass: Option<u64>,
) -> Result<()> {
    let identity = super::instance::source_identity_scope(source.borrow().as_ref(), config.phase)?;
    let (shapes, by_root) = build_shapes(&config.trees)?;
    let shapes = Rc::new(shapes);
    let book = Rc::new(std::cell::RefCell::new(InstanceBook::realize_plan(
        &config.lanes,
        shapes.as_slice(),
        &by_root,
        config.benchmark_id.clone(),
        config.cache_bust_target,
        identity.clone(),
    )?));
    if let Some(base) = full_pass {
        book.borrow_mut().start_full_pass(base, &config.lanes)?;
    }

    // One branch ledger per phase, shared by the primer and pressure passes.
    // The baseline primer pass never registers (the oracle's baseline warmup
    // does not seed the orchestrator — 626-768); inherited members register at
    // pressure activation, after the primer barrier.
    let ledger: SharedLedger = Rc::new(std::cell::RefCell::new(AgenticBranchLedger::default()));
    *ledger_slot.borrow_mut() = Some(ledger.clone());

    let pressure_enabled = config.warmup_requests_per_lane.is_some()
        || config
            .cache_warmup_duration_s
            .is_some_and(|d| d.is_finite() && d > 0.0);

    // Pass 1: baseline primers (oracle `_execute_warmup`). Primers never
    // advance a member's snapshot cursor, never spawn, and are quota-free.
    let primer_driver = Driver::new(
        runtime.clone(),
        source.clone(),
        book.clone(),
        shapes.clone(),
        config.lanes.clone(),
        system_idle.clone(),
        DriveConfig {
            phase: AgenticPhase::Warmup,
            priming: true,
            chain: false,
            zero_idle: false,
            build_options: phase_build_options(config),
            quota_per_lane: None,
            recycle_on_drain: false,
            gate_active: false,
            fail_fast,
        },
        ledger.clone(),
        // The primer driver runs with `gate_active: false`, which short-circuits
        // every gate use, so the dataset-wide cross-stream predecessor graph
        // would be built and discarded. Pass an empty graph.
        prepare_replay_gate(&book.borrow(), ReplayPredecessors::new(), None, false)?,
    );
    primer_driver.open_leases();
    schedule_primers(&primer_driver, &shapes, config, &runtime);
    runtime.scheduler().wait_idle().await;

    let mut mode = WarmupHandoffMode::BaselinePrimers;

    // Pass 2: accelerated cache pressure (oracle `_start_accelerated_warmup`):
    // zero idle, full causality, per-lane quota or wall-duration drain.
    if pressure_enabled && !runtime.has_fatal_error() && !runtime.is_run_cancelled() {
        mode = WarmupHandoffMode::Pressure;
        // Register inherited members only at pressure activation (after the
        // primer barrier): the oracle's orchestrator seeds on the accelerated
        // dispatch, never in the baseline primer pass.
        register_phase_members(&book, &shapes, &ledger);
        let driver = Driver::new(
            runtime.clone(),
            source.clone(),
            book.clone(),
            shapes.clone(),
            config.lanes.clone(),
            system_idle.clone(),
            DriveConfig {
                phase: AgenticPhase::Warmup,
                priming: false,
                chain: true,
                zero_idle: true,
                build_options: phase_build_options(config),
                quota_per_lane: config.warmup_requests_per_lane,
                // Pressure recycles drained lanes in BOTH quota and duration
                // modes until the cutoff latch/admission closes (oracle
                // `_handle_accelerated_warmup_return`).
                recycle_on_drain: true,
                gate_active: true,
                fail_fast,
            },
            ledger.clone(),
            prepare_replay_gate(&book.borrow(), prepare_predecessors(&shapes), None, true)?,
        );
        driver.install_transport_start_observer();
        let anchor_ns = runtime.now_ns();
        dispatch_all_live(&driver, anchor_ns);
        if let Some(duration_s) = config.cache_warmup_duration_s
            && duration_s.is_finite()
            && duration_s > 0.0
        {
            // The Clock-driven drain timer: latch the drain, pause gate
            // releases, and cancel not-yet-issued dispatches; already-issued
            // requests drain through `wait_idle` (oracle
            // `_finish_accelerated_warmup`).
            let duration_ns = (duration_s * 1_000_000_000.0) as i64;
            let draining = driver.draining.clone();
            let gate = driver.gate().clone();
            let timer_runtime = runtime.clone();
            let timer_driver = driver.clone();
            runtime.scheduler().schedule_later(
                duration_ns,
                Box::pin(async move {
                    draining.set(true);
                    timer_driver.defer_queued_pressure();
                    finish_accelerated(&gate);
                    timer_runtime.scheduler().cancel_pending();
                }),
            );
        }
        runtime.scheduler().wait_idle().await;
        driver.complete_phase();
    }

    // Publish the pure logical handoff: same UUID graph/marker/origin, current
    // cursors and completed frontier, shared sampler/ledger cursors. No
    // request body, backend, or timer crosses the boundary. A warmup phase
    // that recorded a fatal error or was cancelled publishes nothing:
    // profiling must never resume from an incomplete warmup.
    if !runtime.has_fatal_error() && !runtime.is_run_cancelled() {
        let handoff = {
            let book = book.borrow();
            book.to_handoff(
                shapes.as_slice(),
                |instance| {
                    // Completed frontier = recorded history merged with live
                    // cursors (the cursor of a dormant member is its causal 0,
                    // never its recorded prefix).
                    let mut prefixes = instance.recorded_prefixes.clone();
                    for member in &instance.members {
                        let entry = prefixes
                            .entry(member.template_id.clone())
                            .or_insert(0_usize);
                        *entry = (*entry).max(member.next_index);
                    }
                    prefixes
                },
                mode,
            )
        };
        if let Ok(mut guard) = config.warmup_handoff.lock() {
            *guard = Some(handoff);
        }
    }
    primer_driver.complete_phase();
    primer_driver.close_leases();
    Ok(())
}

/// Schedule every mid-flight member's baseline primer at its globally aligned
/// offset: `lead = min(t* - ts[k-1], system idle cap)`, fire at
/// `max_lead - lead`; a member without a recorded primer timestamp fires at 0
/// (oracle `_execute_warmup` spread alignment).
fn schedule_primers(
    driver: &Rc<Driver>,
    shapes: &[TreeShape],
    config: &AgenticReplayConfig,
    runtime: &Rc<ScheduledRuntime>,
) {
    let book = driver.book();
    let mut primers: Vec<(usize, usize, usize)> = Vec::new(); // (lane, occurrence, primer index)
    let mut leads: Vec<Option<f64>> = Vec::new();
    {
        let book = book.borrow();
        for (lane, instance) in book.lanes.iter().enumerate() {
            let Some(instance) = instance.as_ref() else {
                continue;
            };
            let shape = &shapes[instance.shape_index];
            for member in &instance.members {
                if member.state != MemberState::Live || member.next_index == 0 {
                    continue;
                }
                let primer_index = member.next_index - 1;
                let lead = shape
                    .timestamp_ms(&member.template_id, primer_index)
                    .map(|ts| {
                        crate::agentx::trajectory_source::capped_warmup_lead_ms(
                            instance.origin_ms - ts,
                            config.system_idle_gap_cap_ms,
                        )
                    });
                primers.push((lane, member.occurrence, primer_index));
                leads.push(lead);
            }
        }
    }
    // Body preparation is synchronous on the issuer. Finish it before choosing
    // the shared anchor, or preparation can make every primer deadline overdue
    // and collapse an authored spread into a burst.
    let (prepared, mut leads): (Vec<_>, Vec<_>) = primers
        .into_iter()
        .zip(leads)
        .filter_map(|((lane, occurrence, primer_index), lead)| {
            driver
                .prepare_primer(lane, occurrence, primer_index)
                .map(|turn| ((lane, occurrence, turn), lead))
        })
        .unzip();
    if runtime.has_fatal_error() {
        // Preparation failure already canceled pending work. Do not enrol an
        // earlier success under a fresh epoch after that cancellation.
        return;
    }
    if let Some(layout) = &config.lanes.loop_layout {
        leads = loop_ramp_leads_ms(layout.ramp_ms(), leads.len());
    }
    // Burst mode issues every primer immediately; spread mode globally aligns
    // by max_lead - lead (oracle `_execute_warmup`, 735-742 vs 750-768).
    let offsets = if config.burst_phase_starts {
        vec![0.0; leads.len()]
    } else {
        warmup_dispatch_offsets_ms(&leads)
    };
    let lead_ns = if runtime.clock().is_virtual() {
        0
    } else {
        SCHEDULE_START_LEAD_NS
    };
    let anchor_ns = runtime.now_ns().saturating_add(lead_ns);
    for ((lane, occurrence, turn), offset_ms) in prepared.into_iter().zip(offsets) {
        let target_ns = anchor_ns.saturating_add((offset_ms.max(0.0) * NS_PER_MS) as i64);
        driver.schedule_primer(lane, occurrence, turn, target_ns);
    }
}

/// A loop scenario's primer leads (oracle `_execute_warmup` pass 2 under
/// `is_loop`): the primer at `position` of `count` leads by
/// `ramp_ms * (1 - position / count)`, so spread dispatch sends them evenly
/// over the ramp in prepared order instead of aligning recorded leads.
fn loop_ramp_leads_ms(ramp_ms: f64, count: usize) -> Vec<Option<f64>> {
    (0..count)
        .map(|position| Some(ramp_ms * (1.0 - position as f64 / count as f64)))
        .collect()
}

/// Dispatch every live member of every lane at `target_ns` (the pressure
/// zero-idle entry).
fn dispatch_all_live(driver: &Rc<Driver>, target_ns: i64) {
    driver.activate_pressure_pacing();
    let live: Vec<(usize, usize)> = {
        let book = driver.book().borrow();
        book.lanes
            .iter()
            .enumerate()
            .flat_map(|(lane, instance)| {
                instance
                    .as_ref()
                    .map(|instance| {
                        instance
                            .members
                            .iter()
                            .filter(|member| member.state == MemberState::Live)
                            .map(|member| (lane, member.occurrence))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default()
                    .into_iter()
            })
            .collect()
    };
    for (lane, occurrence) in live {
        #[cfg(test)]
        PRESSURE_ORDER_PROBE.with(|slot| {
            if let Some(probe) = slot.borrow_mut().as_mut() {
                let book = driver.book().borrow();
                let instance = book.lanes[lane].as_ref().unwrap();
                let member = &instance.members[occurrence];
                probe.members.push(PressureProbeMember {
                    lane,
                    occurrence,
                    conversation_id: member.template_id.clone(),
                    turn_index: member.next_index,
                    root_id: instance.root_uuid().to_string(),
                });
            }
        });
        driver.schedule_member(lane, occurrence, target_ns);
    }
}

/// Admission-free profiling state rebuilt before the phase clock starts.
pub(super) struct PreparedProfiling {
    shapes: Rc<Vec<TreeShape>>,
    by_root: HashMap<String, usize>,
    book: Rc<std::cell::RefCell<InstanceBook>>,
    sort_handoff_dispatch: bool,
    gate: ReplayGate,
}

/// Consume the logical frontier without admitting owners or arming timers.
#[cfg(test)]
pub(super) fn prepare_profiling(
    config: &AgenticReplayConfig,
    identity: aiperf_core::dispatch::identity::IdentityScope,
) -> Result<PreparedProfiling> {
    prepare_profiling_with_full_pass(config, identity, None)
}

/// Prepare profiling with an optional global full-pass cursor for `sessions: all`.
pub(super) fn prepare_profiling_with_full_pass(
    config: &AgenticReplayConfig,
    identity: aiperf_core::dispatch::identity::IdentityScope,
    full_pass: Option<u64>,
) -> Result<PreparedProfiling> {
    let (shapes, by_root) = build_shapes(&config.trees)?;
    let shapes = Rc::new(shapes);
    let lane_count = config.lanes.lanes.len();
    let handoff = super::take_profiling_warmup_handoff(&config.warmup_handoff);
    let sort_handoff_dispatch = handoff
        .as_ref()
        .is_some_and(|handoff| handoff.mode == WarmupHandoffMode::Pressure);
    let book = Rc::new(std::cell::RefCell::new(match handoff {
        Some(handoff) => InstanceBook::resume(
            &handoff,
            shapes.as_slice(),
            &by_root,
            lane_count,
            config.benchmark_id.clone(),
            config.cache_bust_target,
            identity.clone(),
        )?,
        // No warmup phase ran: realize the initial snapshots directly.
        None => InstanceBook::realize_plan(
            &config.lanes,
            shapes.as_slice(),
            &by_root,
            config.benchmark_id.clone(),
            config.cache_bust_target,
            identity.clone(),
        )?,
    }));
    let gate = prepare_replay_gate(
        &book.borrow(),
        prepare_predecessors(&shapes),
        config.root_idle_gap_cap_seconds,
        true,
    )?;
    if let Some(base) = full_pass {
        book.borrow_mut().start_full_pass(base, &config.lanes)?;
    }
    Ok(PreparedProfiling {
        shapes,
        by_root,
        book,
        sort_handoff_dispatch,
        gate,
    })
}

/// Observe one initial root at its lane boundary, with a test-only order probe.
fn observe_initial_idle_root(driver: &Rc<Driver>, root_id: &str) {
    #[cfg(test)]
    INITIAL_IDLE_ORDER_PROBE.with(|slot| {
        if let Some(events) = slot.borrow_mut().as_mut() {
            events.push(InitialIdleOrderEvent::Observe(root_id.to_string()));
        }
    });
    driver.observe_initial_idle_root(root_id);
}

/// Arm initial members in source-lane order. Zero-at-anchor members issue
/// inline; future-timer roots are observed at each lane boundary, before the
/// next lane or cooperative yield can run their work.
pub(super) async fn arm_initial_profiling_members(
    driver: &Rc<Driver>,
    runtime: &Rc<ScheduledRuntime>,
    prepared: Vec<PreparedInitialMember>,
) -> usize {
    let mut armed_members = 0;
    let mut current_idle_root: Option<Rc<str>> = None;
    let mut yield_pending = false;
    #[cfg(test)]
    let final_yield_index = prepared.len();
    for (index, member) in prepared.into_iter().enumerate() {
        let lane_changed = current_idle_root
            .as_ref()
            .is_some_and(|root| root != &member.root_id);
        let threshold_yield = index > 0 && index % 1024 == 0;
        yield_pending |= threshold_yield;
        if lane_changed && let Some(root) = current_idle_root.take() {
            observe_initial_idle_root(driver, &root);
            if yield_pending {
                #[cfg(test)]
                INITIAL_IDLE_ORDER_PROBE.with(|slot| {
                    if let Some(events) = slot.borrow_mut().as_mut() {
                        events.push(InitialIdleOrderEvent::Yield(index));
                    }
                });
                tokio::task::yield_now().await;
                yield_pending = false;
            }
        }
        // A threshold within one lane must not let its armed work run before
        // that lane's observation. Defer it to the lane boundary instead.
        if runtime.has_fatal_error() || !runtime.can_send_child_turn() {
            break;
        }
        current_idle_root = Some(member.root_id.clone());
        driver.arm_initial_profiling_member(member);
        armed_members += 1;
    }
    if !runtime.has_fatal_error() && runtime.can_send_child_turn() {
        if let Some(root) = current_idle_root {
            observe_initial_idle_root(driver, &root);
        }
        if yield_pending {
            #[cfg(test)]
            INITIAL_IDLE_ORDER_PROBE.with(|slot| {
                if let Some(events) = slot.borrow_mut().as_mut() {
                    events.push(InitialIdleOrderEvent::Yield(final_yield_index));
                }
            });
            tokio::task::yield_now().await;
        }
    }
    armed_members
}

/// Admit and dispatch the prepared frontier against the live phase clock.
// The phase entry point threads the workload's phase-scoped inputs through
// unchanged, as `Driver::new` does; bundling them would only rename the list.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_profiling(
    runtime: Rc<ScheduledRuntime>,
    source: Rc<std::cell::RefCell<Box<dyn ConversationSource>>>,
    config: &AgenticReplayConfig,
    system_idle: Option<Rc<super::SystemIdleObserver>>,
    ledger_slot: &LedgerSlot,
    driver_slot: &std::cell::RefCell<Option<Rc<Driver>>>,
    prepared: PreparedProfiling,
    fail_fast: bool,
) -> Result<()> {
    let entered_ns = runtime.now_ns();
    let PreparedProfiling {
        shapes,
        by_root,
        book,
        sort_handoff_dispatch,
        mut gate,
    } = prepared;

    // A lane whose tree fully drained before profiling starts draws its next
    // root from the shared sampler and replays it from original turn 0.
    // Admission precedes realization: a refused admission (session cap/stop)
    // leaves the lane empty without minting an identity or burning a pass.
    {
        let mut book_mut = book.borrow_mut();
        for lane in 0..book_mut.lanes.len() {
            let needs_draw = book_mut.lanes[lane].as_ref().is_none_or(|instance| {
                !instance
                    .members
                    .iter()
                    .any(|member| member.state == MemberState::Live)
            });
            if !needs_draw {
                continue;
            }
            let Some(root) = book_mut.draw_recycle_root(lane, &config.lanes, |root| {
                by_root
                    .get(root)
                    .is_some_and(|&index| shapes[index].root_turn_count() > 0)
            }) else {
                continue;
            };
            let Some(&shape_index) = by_root.get(&root) else {
                tracing::warn!(lane, root = %root, "profiling refill root has no tree shape");
                continue;
            };
            let planned = shapes[shape_index].root_turn_count() as u64;
            let root_uuid = book_mut.recycle_root_uuid(lane, &root)?;
            let lease = match runtime.try_open_tree_owner(root_uuid, planned) {
                Ok(lease) => lease,
                Err(TreeOwnerAdmissionError::Refused(_)) => continue,
                Err(error) => {
                    runtime.record_fatal_error(anyhow::anyhow!(
                        "profiling refill tree owner admission failed: {error}"
                    ));
                    break;
                }
            };
            let previous_root = book_mut.lanes[lane]
                .as_ref()
                .map(|instance| instance.root_id());
            if let Err(error) =
                book_mut.realize_recycle(lane, &root, root_uuid, shapes.as_slice(), &by_root)
            {
                runtime.record_fatal_error(anyhow::anyhow!(error));
                break;
            }
            if let Some(instance) = book_mut.lanes.get_mut(lane).and_then(Option::as_mut) {
                instance.lease = Some(lease);
                if let Some(previous_root) = previous_root {
                    gate.close_root(&previous_root);
                }
                seed_replay_root(&mut gate, instance)?;
            }
        }
    }

    let refill_done_ns = runtime.now_ns();
    // One branch ledger per phase; register the inherited live members once
    // (oracle seed_snapshot counting), then share it with the driver.
    let ledger: SharedLedger = Rc::new(std::cell::RefCell::new(AgenticBranchLedger::default()));
    register_phase_members(&book, &shapes, &ledger);
    *ledger_slot.borrow_mut() = Some(ledger.clone());

    let driver = Driver::new(
        runtime.clone(),
        source.clone(),
        book.clone(),
        shapes.clone(),
        config.lanes.clone(),
        system_idle,
        DriveConfig {
            phase: AgenticPhase::Profiling,
            priming: false,
            chain: true,
            zero_idle: false,
            build_options: phase_build_options(config),
            quota_per_lane: None,
            recycle_on_drain: true,
            gate_active: true,
            fail_fast,
        },
        ledger.clone(),
        gate,
    );
    driver.install_transport_start_observer();
    // Install custody before any scheduled work or await: the runner aborts
    // execute on duration cutoff, but still owes this driver's cutoff/drain hooks.
    *driver_slot.borrow_mut() = Some(driver.clone());
    driver.open_leases();
    let driver_ready_ns = runtime.now_ns();

    // Phase anchor: the minimum dispatchable offset across every lane's
    // non-waiting live members (burst anchors each lane on its own minimum).
    // Waiting parents keep their origin-anchored offset as their join
    // deadline, sharing this anchor (oracle 1750-1762).
    struct InitialLane {
        members: Vec<(usize, f64)>,
        anchor: Option<f64>,
        snapshot_timing: bool,
    }
    let mut per_lane = (0..book.borrow().lanes.len())
        .map(|_| InitialLane {
            members: Vec::new(),
            anchor: None,
            snapshot_timing: false,
        })
        .collect::<Vec<_>>();
    let mut global_anchor: Option<f64> = None;
    {
        let book = driver.book().borrow();
        for (lane, instance) in book.lanes.iter().enumerate() {
            let Some(instance) = instance.as_ref() else {
                continue;
            };
            let shape = &shapes[instance.shape_index];
            // A timestamp-less trajectory issues its initial profiling
            // turn immediately, outside the recorded global spread. Pressure
            // handoff creates real runtime snapshots for those sources too.
            per_lane[lane].snapshot_timing = sort_handoff_dispatch
                || config.lanes.loop_layout.is_some()
                || shape.intervals.values().any(|turns| {
                    turns
                        .iter()
                        .any(|turn| turn.timestamp_ms.is_some_and(f64::is_finite))
                });
            for member in &instance.members {
                if member.state != MemberState::Live {
                    continue;
                }
                let offset = shape.offset_from_origin_ms(
                    &member.template_id,
                    member.next_index,
                    instance.origin_ms,
                );
                per_lane[lane].members.push((member.occurrence, offset));
                if offset.is_finite() && instance.waiting_join(shape, member.occurrence).is_none() {
                    per_lane[lane].anchor =
                        Some(per_lane[lane].anchor.map_or(offset, |min| min.min(offset)));
                    if per_lane[lane].snapshot_timing {
                        global_anchor = Some(global_anchor.map_or(offset, |min| min.min(offset)));
                    }
                }
            }
        }
    }
    let global_anchor = global_anchor.unwrap_or(0.0);
    // Profiling has no artificial real-clock lead: oracle zero-offset turns
    // are immediately eligible after their post-start frontier is prepared.
    let anchor_ns = runtime.now_ns();
    let scheduled: Vec<(usize, usize, f64)> = {
        let book = driver.book().borrow();
        let mut out = Vec::new();
        for (lane, mut frontier) in per_lane.into_iter().enumerate() {
            let Some(instance) = book.lanes[lane].as_ref() else {
                continue;
            };
            let shape = &shapes[instance.shape_index];
            let lane_anchor = if config.burst_phase_starts || !frontier.snapshot_timing {
                frontier.anchor.unwrap_or(0.0)
            } else {
                // Preserve the release-pinned recorded offsets across lanes;
                // an idle watchdog must not redistribute their initial starts.
                global_anchor
            };
            if sort_handoff_dispatch {
                // Accelerated-warmup finalize orders each lane's surviving
                // streams by depth and retained UUID. Only the dispatch view
                // changes; source occurrences and predecessor keys stay fixed.
                frontier.members.sort_by(|&(left, _), &(right, _)| {
                    shape.members[left]
                        .depth
                        .cmp(&shape.members[right].depth)
                        .then_with(|| {
                            instance.members[left]
                                .session_id
                                .cmp(&instance.members[right].session_id)
                        })
                });
            }
            for (occurrence, offset) in frontier.members {
                out.push((lane, occurrence, (offset - lane_anchor).max(0.0)));
            }
        }
        out
    };
    let scheduling_started_ns = runtime.now_ns();
    let prepared = scheduled
        .into_iter()
        .filter_map(|(lane, occurrence, offset_ms)| {
            let target_ns = anchor_ns.saturating_add((offset_ms.max(0.0) * NS_PER_MS) as i64);
            driver.prepare_initial_profiling_member(lane, occurrence, target_ns, offset_ms <= 0.0)
        })
        .collect::<Vec<_>>();
    let initial_members = prepared.len();
    let custody_ready_ns = runtime.now_ns();
    let armed_members = arm_initial_profiling_members(&driver, &runtime, prepared).await;
    driver.mark_frontier_armed();
    tracing::info!(
        initial_members,
        armed_members,
        custody_ms = (custody_ready_ns - scheduling_started_ns) as f64 / NS_PER_MS,
        refill_ms = (refill_done_ns - entered_ns) as f64 / NS_PER_MS,
        driver_ms = (driver_ready_ns - refill_done_ns) as f64 / NS_PER_MS,
        frontier_ms = (scheduling_started_ns - driver_ready_ns) as f64 / NS_PER_MS,
        scheduling_ms = (runtime.now_ns() - scheduling_started_ns) as f64 / NS_PER_MS,
        "Profiling dispatch frontier armed"
    );

    runtime.scheduler().wait_idle().await;
    // Settle the profiling cutoff: children whose pending dispatch was canceled
    // at the boundary count truncated (origin-aware); accepted and
    // mid-conversation members are unaffected. (Warmup never settles this way
    // — its handoff preserves the deferred frontier and its counts.)
    driver.finalize_cutoff();
    driver.complete_phase();
    driver.close_leases();
    Ok(())
}

#[cfg(test)]
mod loop_ramp_tests {
    use super::loop_ramp_leads_ms;
    use crate::agentx::trajectory_source::warmup_dispatch_offsets_ms;

    /// Oracle pass 2 under `is_loop`: leads `ramp * (1 - i / n)`, so spread
    /// dispatch sends primer `i` at `ramp * i / n`, in prepared order.
    #[test]
    fn loop_primers_spread_evenly_over_the_ramp() {
        let leads = loop_ramp_leads_ms(300_000.0, 4);
        assert_eq!(
            leads,
            [
                Some(300_000.0),
                Some(225_000.0),
                Some(150_000.0),
                Some(75_000.0)
            ]
        );
        assert_eq!(
            warmup_dispatch_offsets_ms(&leads),
            [0.0, 75_000.0, 150_000.0, 225_000.0]
        );
        assert!(loop_ramp_leads_ms(300_000.0, 0).is_empty());
    }
}
