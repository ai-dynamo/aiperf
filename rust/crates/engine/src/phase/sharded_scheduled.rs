// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thread-per-core sharded scheduled execution.
//!
//! Each worker thread owns its scheduler, admission state, transport, capture,
//! current-thread runtime, and `LocalSet`. Workers stamp global ordinals through
//! [`IssuanceAuthority`](aiperf_core::model::distributed::IssuanceAuthority), then their record
//! shards are merged.
//!
//! # The two-level `(worker_group × thread)` partition
//!
//! For worker group `c` of `worker_groups` and thread `t` of `W`, the nested partition is
//!
//! ```text
//!     partition_t = ModuloWorkerGroupPartition::new(c + worker groups*t, worker groups*W)
//! ```
//!
//! Since `c + worker_groups*t ≡ c (mod worker_groups)`, each thread's ownership is a subset of
//! its worker group's ownership. The `W` residues tile that ownership exactly. The
//! alternative `c*W + t` does not preserve the worker group residue when `worker_groups > 1`.
//!
//! # Per-thread workload partition
//!
//! Each thread partitions the worker-group-local phase budget by `W`:
//! - `requests → owned_positions(worker_group_requests, t, W)` (its round-robin share);
//! - `concurrency`/`prefill_concurrency → owned_positions(cap, t, W).max(1)`;
//! - `rate → worker_group_rate / W`.
//!
//! This nested request count equals `owned_positions(global, c + worker_groups*t,
//! worker_groups*W)`, so all threads together stamp a permutation of `0..total`, as
//! required by `crate::distributed::merge_records_in_global_order`.
//!
//! # Ordinal bases
//!
//! The autonomous issuer stamps `phase_base + within*(worker_groups*W) + (c + worker_groups*t)`.
//! Controller children receive `phase_base` values through
//! `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES`; single-process runs derive them from phase
//! request budgets with `compute_phase_ordinal_bases`.
//!
//! # Worker-group-local responsibilities
//!
//! The main thread owns artifacts, side-channel telemetry, shard merging,
//! reporting, and controller transport. Worker threads only execute workloads,
//! dispatch requests, and capture records.

use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use anyhow::{Context, Result, anyhow, bail, ensure};

use aiperf_core::config::model::DispatchMode;
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::model::distributed::owned_positions;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use {
    crate::capture::execute::capture_service::processors::ScheduledShardOutcome,
    crate::capture::execute::sharded_live::LiveTickSummary,
    crate::capture::execute::sharded_live::ShardLiveUpdate,
    crate::capture::execute::sharded_live::ShardPhaseStates,
    crate::capture::execute::sharded_live::merge_worker_group_observation,
    crate::phase::execute::sharding::ShardedShared,
    crate::phase::execute::sharding::execute_scheduled_shard,
};

/// Coordinator-owned OS listener; its lifetime must span the entire shard run.
#[derive(Default)]
pub struct ShardedSignalGuard {
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for ShardedSignalGuard {
    fn drop(&mut self) {
        if let Some(handle) = &self.handle {
            handle.abort();
        }
    }
}

/// Resolve one shared cancellation source before constructing origins or workers.
/// External owners remain authoritative. Only a real-clock, source-less local
/// run installs OS listeners, synchronously, on the coordinator's LocalSet.
pub fn prepare_sharded_cancellation(
    clock_is_virtual: bool,
    supplied: Option<RunCancellation>,
) -> Result<(Option<RunCancellation>, ShardedSignalGuard)> {
    if clock_is_virtual || supplied.is_some() {
        return Ok((supplied, ShardedSignalGuard::default()));
    }
    #[cfg(any(unix, windows))]
    {
        let signals = sharded_os_signals()?;
        let cancellation = RunCancellation::new();
        let handle = tokio::task::spawn_local(drive_sharded_signals(cancellation.clone(), signals));
        Ok((
            Some(cancellation),
            ShardedSignalGuard {
                handle: Some(handle),
            },
        ))
    }
    #[cfg(not(any(unix, windows)))]
    {
        // Preserve the existing signal-free behavior on unsupported platforms.
        Ok((None, ShardedSignalGuard::default()))
    }
}

#[cfg(unix)]
fn sharded_os_signals() -> Result<impl futures::Stream<Item = ()>> {
    use tokio::signal::unix::{SignalKind, signal};
    let interrupt =
        signal(SignalKind::interrupt()).context("registering sharded SIGINT listener")?;
    let terminate =
        signal(SignalKind::terminate()).context("registering sharded SIGTERM listener")?;
    Ok(futures::stream::unfold(
        (interrupt, terminate),
        |(mut interrupt, mut terminate)| async move {
            let signal = tokio::select! {
                signal = interrupt.recv() => signal,
                signal = terminate.recv() => signal,
            };
            signal.map(|()| ((), (interrupt, terminate)))
        },
    ))
}

#[cfg(windows)]
fn sharded_os_signals() -> Result<impl futures::Stream<Item = ()>> {
    let interrupt =
        tokio::signal::windows::ctrl_c().context("registering sharded Ctrl+C listener")?;
    let brk =
        tokio::signal::windows::ctrl_break().context("registering sharded Ctrl+Break listener")?;
    Ok(futures::stream::unfold(
        (interrupt, brk),
        |(mut interrupt, mut brk)| async move {
            let signal = tokio::select! {
                signal = interrupt.recv() => signal,
                signal = brk.recv() => signal,
            };
            signal.map(|()| ((), (interrupt, brk)))
        },
    ))
}

async fn drive_sharded_signals(
    cancellation: RunCancellation,
    signals: impl futures::Stream<Item = ()>,
) {
    use futures::StreamExt;
    tokio::pin!(signals);
    if signals.next().await.is_some() {
        cancellation.cancel();
        if signals.next().await.is_some() {
            cancellation.force();
        }
    }
}

/// Partition a phase across the worker group's worker threads.
///
/// `fixed_schedule` is partitioned by conversation in
/// [`NativeDatasetConversationSource`](aiperf_workloads::multiturn).
///
/// The split follows one rule: **work budgets are partitioned, admission caps are
/// gated**.
///
/// `requests` and `sessions` are work budgets, and are ALWAYS sliced into this
/// thread's `1/workers` share in every dispatch mode, so the threads together
/// dispatch exactly the authored total (`owned_positions` tiles exactly).
///
/// `concurrency` and `prefill_concurrency` are admission caps. Under
/// [`DispatchMode::Independent`] both are statically partitioned per thread
/// (`owned_cap`, floored to one), which is what strands capacity under uneven
/// completion times — the share a finished thread still owns cannot be lent
/// to a busy one — and over-subscribes whenever the cap is below the thread
/// count ([`admitting_workers`] clamps the latter). The single-coordinator
/// [`DispatchMode::Centralized`] pipeline passes `workers == 1`, so one loop
/// holds the full worker-group-level cap in its own local pool and the caps
/// are left at the worker-group-local value.
///
/// Scalar rate and series-point QPS slice `1/workers` only under `Independent` on
/// Poisson/Constant/Gamma phases; series-point times remain unchanged.
///
/// Caps are gated only on the request-rate phase shapes
/// (`Concurrency`/`Poisson`/`Constant`/`Gamma`). `UserCentric` builds its own
/// internal session pool independent of this seam, so its `rate`/`users`/
/// `concurrency` slice per thread in every dispatch mode and only its shared
/// `prefill_concurrency` follows the mode; `FixedSchedule` has no concurrency or
/// rate concept at all and is left untouched entirely.
pub fn slice_phase_for_thread(
    phase: &PhaseSpec,
    thread_id: usize,
    workers: u32,
    dispatch_mode: DispatchMode,
) -> PhaseSpec {
    let t = thread_id as u32;
    let owned_budget = |value: u64| owned_positions(value, t, workers);
    // Admission caps split by the same round-robin share, floored to 1 so a cap
    // below the thread count over-subscribes to `workers` rather than starving a
    // thread — the same bounded trade the distributed per-worker-group split accepts.
    let owned_cap = |value: usize| owned_positions(value as u64, t, workers).max(1) as usize;
    // `UserCentric`'s `users`/`concurrency` split with NO floor: `admitting_workers`
    // (called before any worker thread spawns — see its doc) already clamps the
    // spawned thread count to the smallest authored static cap, so every spawned
    // thread here is guaranteed a genuine (non-zero) share. Flooring here would
    // reintroduce the exact over-subscription `admitting_workers` exists to prevent.
    let owned_share = |value: usize| owned_positions(value as u64, t, workers) as usize;
    let scaled_rate = |rate: f64| rate / workers as f64;
    // The series retargets the same local interval generator as the scalar rate.
    // Partition QPS, not time: all independent threads follow the authored curve
    // on the same phase timeline while their shares sum to its global rate.
    let scale_rate_series = |common: &mut aiperf_core::protocol::protocol_dto::PhaseCommonSpec| {
        if let Some(series) = &mut common.rate_series {
            for point in &mut series.points {
                point.qps = scaled_rate(point.qps);
            }
        }
    };
    // Only `Independent` partitions concurrency+rate per thread. The single-coordinator
    // `Centralized` pipeline reaches this with `workers == 1` and holds the full cap in
    // one local pool.
    let slices_admission = matches!(dispatch_mode, DispatchMode::Independent);

    let mut sliced = phase.clone();
    match &mut sliced {
        PhaseSpec::Concurrency {
            common,
            concurrency,
        } => {
            slice_common(common, &owned_budget, &owned_cap, slices_admission);
            if slices_admission {
                *concurrency = owned_cap(*concurrency);
            }
        }
        PhaseSpec::Poisson {
            common,
            rate,
            concurrency,
        }
        | PhaseSpec::Constant {
            common,
            rate,
            concurrency,
        } => {
            slice_common(common, &owned_budget, &owned_cap, slices_admission);
            if slices_admission {
                scale_rate_series(common);
                *rate = scaled_rate(*rate);
                if let Some(cap) = concurrency {
                    *cap = owned_cap(*cap);
                }
            }
        }
        PhaseSpec::Gamma {
            common,
            rate,
            concurrency,
            ..
        }
        | PhaseSpec::NeymanScott {
            common,
            rate,
            concurrency,
            ..
        }
        | PhaseSpec::BartlettLewis {
            common,
            rate,
            concurrency,
            ..
        }
        | PhaseSpec::Cox {
            common,
            rate,
            concurrency,
            ..
        } => {
            slice_common(common, &owned_budget, &owned_cap, slices_admission);
            if slices_admission {
                scale_rate_series(common);
                *rate = scaled_rate(*rate);
                if let Some(cap) = concurrency {
                    *cap = owned_cap(*cap);
                }
            }
        }
        // Open-loop churn is aggregate-equivalent across shards, but the
        // per-turn-shape split is timing-dependent. Unaffected by dispatch
        // mode: `UserCentric` owns its own session pool (see the function doc).
        PhaseSpec::UserCentric {
            common,
            rate,
            users,
            concurrency,
        } => {
            slice_common(common, &owned_budget, &owned_cap, slices_admission);
            let authored_users = *users;
            let owned_users = owned_share(authored_users);
            *users = owned_users;
            // Scale by this thread's EXACT user-share fraction, not `1/workers`: an
            // uneven split (e.g. 10 users over 4 threads: 3/3/2/2) still gives every
            // individual user its authored inter-turn gap, because `rate` is the
            // aggregate arrival rate across `authored_users` users and each user
            // contributes `rate / authored_users` of it.
            *rate = if authored_users > 0 {
                *rate * owned_users as f64 / authored_users as f64
            } else {
                0.0
            };
            if let Some(cap) = concurrency {
                *cap = owned_share(*cap);
            }
        }
        // The trace owns a fixed phase's work bounds (each thread replays its
        // own partition), but its admission caps split like any other phase's.
        PhaseSpec::FixedSchedule {
            common,
            concurrency,
            ..
        } => {
            if slices_admission {
                if let Some(prefill) = common.prefill_concurrency {
                    common.prefill_concurrency = Some(owned_cap(prefill));
                }
                if let Some(cap) = concurrency {
                    *cap = owned_cap(*cap);
                }
            }
        }
        PhaseSpec::AgenticReplay { .. } => {}
        // `source_paced` is graph-only and refused for the scheduled workload
        // before this runs (`validate_source_paced`);
        // it authors no rate or concurrency for a shard slice to own.
        PhaseSpec::SourcePaced { .. } => {}
    }
    sliced
}

/// Per-thread arrival stagger for a [`DispatchMode::Independent`] rate-paced
/// phase (Poisson/Gamma/Constant).
///
/// Independent dispatch slices the phase rate `1/workers` per thread
/// ([`slice_phase_for_thread`]) and anchors every thread's local schedule at
/// the same phase start (the workload's local pacing in
/// [`aiperf_workloads::scheduling::request_rate`]). Under a seeded run every thread's interval
/// generator derives from the same run root (`rng_root` in
/// `execute::dataset_build`) and draws one shared sequence; a seedless run
/// draws fresh entropy per thread. With no offset the threads fire together:
/// a constant rate R renders as `workers` near-simultaneous arrivals every
/// `workers/R` ns instead of the single-issuer `1/R` grid under ANY seeding
/// (the constant generator draws no randomness), and a seeded Poisson/Gamma
/// phase degrades to `workers` coincident copies of one renewal sequence.
/// Offsetting thread `shard_id` by `shard_id`/`workers` of one
/// thread-period interleaves those coincident fires with zero cross-thread
/// coordination: for a constant pattern the merged stream IS the exact
/// single-issuer grid, and for seeded Poisson/Gamma the copies spread apart
/// instead of batching (seedless streams are already independent). (Exact
/// renewal-process parity needs [`DispatchMode::Centralized`]'s single issuer.)
///
/// `sliced_rate` is this thread's ALREADY-sliced rate (`rate / workers`), so
/// the thread-period is `workers / rate_global` and the stagger step lands on
/// the single-issuer grid points `shard_id / rate_global`. Returns 0 for any
/// other dispatch mode, `workers <= 1`, or a non-positive or NaN rate (a
/// `Concurrency` phase has no rate to stagger).
pub fn independent_arrival_stagger_ns(
    dispatch_mode: DispatchMode,
    workers: u32,
    shard_id: usize,
    sliced_rate: f64,
) -> i64 {
    if !matches!(dispatch_mode, DispatchMode::Independent) || workers <= 1 {
        return 0;
    }
    if sliced_rate > 0.0 {
        let thread_period_ns = aiperf_workloads::adaptive::intervals::secs_to_ns(1.0 / sliced_rate);
        // Multiply before dividing so the per-step truncation error stays under
        // one nanosecond; saturating so an absurdly small rate cannot overflow.
        (shard_id as i64).saturating_mul(thread_period_ns) / i64::from(workers)
    } else {
        // NaN compares false to everything, landing here too: no grid to
        // stagger onto.
        0
    }
}

/// Slice a phase's shared `requests`/`sessions` budgets and `prefill_concurrency`
/// cap in place.
fn slice_common(
    common: &mut aiperf_core::protocol::protocol_dto::PhaseCommonSpec,
    owned_budget: &impl Fn(u64) -> u64,
    owned_cap: &impl Fn(usize) -> usize,
    slices_prefill: bool,
) {
    if let Some(requests) = common.requests {
        common.requests = Some(owned_budget(requests));
    }
    // `sessions` is a total work budget exactly like `requests`, and
    // `GlobalAdmission` gates concurrency/rate only — it carries no shared
    // started-session counter. Leaving it unsliced makes every thread run the
    // FULL conversation budget out of its own dataset partition, i.e. `workers`x
    // over-dispatch on a multi-turn session-bounded run.
    if let Some(sessions) = common
        .sessions
        .and_then(aiperf_core::config::model::phase::PhaseSessions::count)
    {
        common.sessions = Some(aiperf_core::config::model::phase::PhaseSessions::Count(
            owned_budget(sessions),
        ));
    }
    // `prefill_concurrency` is an admission cap, not a work budget: it slices
    // exactly when `concurrency` does.
    if let Some(prefill) = common.prefill_concurrency
        && slices_prefill
    {
        common.prefill_concurrency = Some(owned_cap(prefill));
    }
}

/// A phase field that names an admission cap statically split per worker thread
/// — i.e. a field [`slice_phase_for_thread`] floors or shares under
/// [`DispatchMode::Independent`], which runs `workers` per-thread loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticCapField {
    /// `PhaseSpec::UserCentric::users`.
    UserCentricUsers,
    /// `PhaseSpec::UserCentric::concurrency`.
    UserCentricConcurrency,
    /// `PhaseCommonSpec::prefill_concurrency` on a `UserCentric` phase under
    /// [`DispatchMode::Independent`], where `owned_cap`'s floor-to-one
    /// otherwise over-subscribes it exactly as on a request-rate phase.
    UserCentricPrefillConcurrency,
    /// `concurrency` on a request-rate phase shape (`Concurrency`/`Poisson`/
    /// `Constant`/`Gamma`) under [`DispatchMode::Independent`], where
    /// `owned_cap`'s floor-to-one otherwise over-subscribes it.
    RequestRateConcurrency,
    /// `PhaseCommonSpec::prefill_concurrency` under [`DispatchMode::Independent`],
    /// for the same reason.
    RequestRatePrefillConcurrency,
}

/// One statically-thread-partitioned cap: the field it names and its
/// worker-group-local (not-yet-thread-sliced) authored value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticCapBound {
    pub field: StaticCapField,
    pub value: usize,
}

/// Return this phase's statically-thread-partitioned caps under `dispatch_mode`.
///
/// Empty for [`DispatchMode::Centralized`]: it runs a single issuer-owned loop
/// holding the full worker-group-level cap in one local pool (`workers == 1` at
/// the point `slice_phase_for_thread` runs), so there is no per-thread floor to
/// over-subscribe. [`DispatchMode::Independent`] thread-slices `UserCentric`'s
/// `users`/`concurrency`/`prefill_concurrency` and a request-rate phase's
/// `concurrency`/`prefill_concurrency` (see `slice_phase_for_thread`'s doc
/// comment), so all of them are eligible there.
pub fn static_cap_bounds(phase: &PhaseSpec, dispatch_mode: DispatchMode) -> Vec<StaticCapBound> {
    if matches!(dispatch_mode, DispatchMode::Centralized) {
        return Vec::new();
    }
    match phase {
        PhaseSpec::UserCentric {
            users,
            concurrency,
            common,
            ..
        } => {
            let mut bounds = vec![StaticCapBound {
                field: StaticCapField::UserCentricUsers,
                value: *users,
            }];
            if let Some(cap) = concurrency {
                bounds.push(StaticCapBound {
                    field: StaticCapField::UserCentricConcurrency,
                    value: *cap,
                });
            }
            if let Some(cap) = common.prefill_concurrency {
                bounds.push(StaticCapBound {
                    field: StaticCapField::UserCentricPrefillConcurrency,
                    value: cap,
                });
            }
            bounds
        }
        PhaseSpec::Concurrency {
            common,
            concurrency,
        } => request_rate_cap_bounds(common, Some(*concurrency)),
        PhaseSpec::Poisson {
            common,
            concurrency,
            ..
        }
        | PhaseSpec::Constant {
            common,
            concurrency,
            ..
        }
        | PhaseSpec::Gamma {
            common,
            concurrency,
            ..
        }
        | PhaseSpec::NeymanScott {
            common,
            concurrency,
            ..
        }
        | PhaseSpec::BartlettLewis {
            common,
            concurrency,
            ..
        }
        | PhaseSpec::Cox {
            common,
            concurrency,
            ..
        } => request_rate_cap_bounds(common, *concurrency),
        _ => Vec::new(),
    }
}

/// Collect the `concurrency`/`prefill_concurrency` bounds shared by every
/// request-rate phase shape.
fn request_rate_cap_bounds(
    common: &aiperf_core::protocol::protocol_dto::PhaseCommonSpec,
    concurrency: Option<usize>,
) -> Vec<StaticCapBound> {
    let mut bounds = Vec::new();
    if let Some(cap) = concurrency {
        bounds.push(StaticCapBound {
            field: StaticCapField::RequestRateConcurrency,
            value: cap,
        });
    }
    if let Some(prefill) = common.prefill_concurrency {
        bounds.push(StaticCapBound {
            field: StaticCapField::RequestRatePrefillConcurrency,
            value: prefill,
        });
    }
    bounds
}

/// Clamp the number of worker threads actually spawned to the smallest
/// statically-thread-partitioned cap authored across `phases`.
///
/// `slice_phase_for_thread` floors a statically-split cap to at least one, so
/// spawning the full `workers` count and then flooring each thread's share
/// over-subscribes whenever a cap is below the thread count (e.g. `--num-users 8`
/// on 16 threads would floor 16 threads to 1 user each, spawning 16 users
/// instead of the authored 8). Narrowing the SPAWNED thread count here instead
/// means every spawned thread is guaranteed a genuine, non-zero share, so
/// [`slice_phase_for_thread`] does not need to floor `UserCentric`'s caps.
///
/// A no-op (`workers` returned unchanged) when this process is a distributed
/// child (`worker_groups != 1`; its worker-group-level phase budgets are already
/// narrowed upstream by the controller, and this function has no view of the
/// other worker groups' shares) or when there is only one thread to begin with.
pub fn admitting_workers(
    phases: &[PhaseSpec],
    workers: u32,
    worker_groups: u32,
    dispatch_mode: DispatchMode,
) -> u32 {
    if worker_groups != 1 || workers <= 1 {
        return workers;
    }
    phases
        .iter()
        .flat_map(|phase| static_cap_bounds(phase, dispatch_mode))
        // A cap of zero is a degenerate authored phase (no work to do); floor the
        // clamp at one rather than propagating a zero-worker spawn count, which
        // `run_sharded_scheduled` rejects outright.
        .map(|bound| (bound.value as u32).max(1))
        .fold(workers, u32::min)
}

/// Fail closed when two phases in `phases` share an authored name.
///
/// The authored phase name is the key of every base map this module produces, so a
/// duplicate name would silently overwrite one phase's base and collapse the two
/// phases onto a single dispatch range — exactly the collision the name key exists
/// to prevent. `validate_phase_names_unique`
/// (`aiperf_core::config::validate`) rejects duplicates case-insensitively
/// upstream, but these producers are `pub` and must not rely on a caller in another
/// crate having run that check.
///
/// The comparison is exact, matching the map key: names that differ only in case are
/// distinct keys here, so they cannot collide in the map.
pub(crate) fn ensure_phase_names_unique(phases: &[PhaseSpec]) -> Result<()> {
    let mut seen = std::collections::HashSet::with_capacity(phases.len());
    for phase in phases {
        let name = phase.common().name.as_str();
        ensure!(
            seen.insert(name),
            "duplicate authored phase name '{name}': phase names must be unique because \
             global ordinal and draw bases are keyed by them"
        );
    }
    Ok(())
}

/// Compute global ordinal bases for a single-process sharded run.
///
/// Controller children must use `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES`; worker-group-local
/// request budgets cannot reconstruct global bases.
///
/// Keyed by authored phase name, not semantic role: two authored phases may share a
/// role (`profiling_a`/`profiling_b`, or a warmup-role phase authored after a
/// profiling one), and each needs its own cumulative base because each restarts its
/// own dispatch-slot counter.
///
/// # Errors
///
/// Fails closed when two phases share an authored name; see
/// `ensure_phase_names_unique`.
pub fn compute_phase_ordinal_bases(
    phases: &[PhaseSpec],
) -> Result<std::collections::HashMap<String, usize>> {
    ensure_phase_names_unique(phases)?;
    let mut bases = std::collections::HashMap::new();
    let mut base = 0usize;
    for phase in phases {
        bases.insert(phase.common().name.clone(), base);
        base += phase.common().requests.unwrap_or(0) as usize;
    }
    Ok(bases)
}

/// Compute the run-global DRAW bases for the sampler frontier.
///
/// Unlike [`compute_phase_ordinal_bases`] — which strides by every phase's
/// request budget so stamped ordinals tile the run — this accumulator counts
/// only phases that draw from the dataset sampler (every variant except an
/// authored `FixedSchedule`, which replays trace rows and never advances the
/// sampler). On the ordinary scheduled path this accumulator serves, the
/// oracle advances its run-long sampler only on the request-rate /
/// concurrency / user-centric shapes, so a fixed-schedule warmup with an
/// explicit request budget must not push the profiling phase's draw base
/// past the position the oracle's cursor actually reached. The
/// oracle's agentic-replay trajectory source also advances its sampler;
/// that mode is outside the scheduled phase shapes above.
///
/// # Errors
///
/// Fails closed when two phases share an authored name; see
/// `ensure_phase_names_unique`.
pub fn compute_phase_draw_bases(
    phases: &[PhaseDrawStop<'_>],
    turn_counts: Option<&[u32]>,
    full_pass_count: Option<u64>,
    turn_order_known: bool,
) -> Result<std::collections::HashMap<String, usize>> {
    let mut bases = std::collections::HashMap::new();
    let mut base = 0usize;
    for (index, phase) in phases.iter().enumerate() {
        ensure!(
            !bases.contains_key(phase.name),
            "duplicate authored phase name '{}': phase names must be unique because \
             global ordinal and draw bases are keyed by them",
            phase.name
        );
        bases.insert(phase.name.to_owned(), base);
        // The final phase's stop never feeds a later base. Avoid walking an
        // authored budget that no consumer can read.
        if index + 1 < phases.len() && !phase.fixed_schedule {
            let sessions = phase
                .sessions
                .and_then(|sessions| sessions.resolve(full_pass_count));
            base += if phase.agentic_replay {
                // AgenticReplay owns a separate lane-plan sampler domain. Its
                // ordinal-only requests AND its session stops are runtime
                // coverage bounds, not positions in the shared scheduled sampler.
                0
            } else {
                draws_for_phase_stop(
                    base as u64,
                    sessions,
                    phase.requests,
                    turn_counts,
                    turn_order_known,
                    phase.concurrency,
                    phase.lookahead,
                    phase.rate_gated,
                )
            } as usize;
        }
    }
    Ok(bases)
}

/// Typed stop facts needed to decide whether a later full pass can replay the
/// sampler cursor. Config and protocol phase owners adapt into this struct
/// explicitly rather than treating their distinct phase types as interchangeable.
#[derive(Clone, Copy)]
pub struct PhaseDrawStop<'a> {
    pub name: &'a str,
    pub sessions: Option<PhaseSessions>,
    pub requests: Option<u64>,
    pub duration: Option<f64>,
    pub concurrency: u64,
    pub fixed_schedule: bool,
    /// Agentic replay uses root-session draws; its ordinal-only request budget
    /// must not enter the sampler-base accumulator.
    pub agentic_replay: bool,
    pub full_pass: bool,
    pub request_rate: bool,
    pub lookahead: bool,
    pub rate_gated: bool,
    pub dynamic: bool,
}

impl<'a> From<&'a PhaseSpec> for PhaseDrawStop<'a> {
    fn from(phase: &'a PhaseSpec) -> Self {
        let common = phase.common();
        let request_rate = matches!(
            phase,
            PhaseSpec::Concurrency { .. }
                | PhaseSpec::Poisson { .. }
                | PhaseSpec::NeymanScott { .. }
                | PhaseSpec::BartlettLewis { .. }
                | PhaseSpec::Cox { .. }
                | PhaseSpec::Gamma { .. }
                | PhaseSpec::Constant { .. }
        );
        Self {
            name: &common.name,
            sessions: common.sessions,
            requests: common.requests,
            duration: common.duration,
            concurrency: phase.concurrency().unwrap_or(0) as u64,
            fixed_schedule: matches!(phase, PhaseSpec::FixedSchedule { .. }),
            agentic_replay: matches!(phase, PhaseSpec::AgenticReplay { .. }),
            full_pass: common.sessions_from_dataset
                || common.sessions.is_some_and(PhaseSessions::is_all),
            request_rate,
            lookahead: request_rate,
            rate_gated: matches!(
                phase,
                PhaseSpec::Poisson { .. }
                    | PhaseSpec::NeymanScott { .. }
                    | PhaseSpec::BartlettLewis { .. }
                    | PhaseSpec::Cox { .. }
                    | PhaseSpec::Gamma { .. }
                    | PhaseSpec::Constant { .. }
            ),
            dynamic: common.adaptive_scale.is_some()
                || common.rate_series.is_some()
                || common.rate_ramp.is_some()
                || common.concurrency_ramp.is_some()
                || common.prefill_ramp.is_some(),
        }
    }
}

/// Refuse a full pass whose base depends on scheduler timing or an unknown
/// terminal root. Single-turn stops and one-request phases are exact at any
/// concurrency. Multi-turn prediction is supported at concurrency one, either
/// from sequential turn counts or from the order-independent all-multi-turn
/// sessions-only shape.
pub fn validate_full_pass_draw_bases(
    phases: &[PhaseDrawStop<'_>],
    turn_counts: Option<&[u32]>,
    turn_order_known: bool,
) -> Result<()> {
    for (index, phase) in phases.iter().enumerate() {
        if phase.fixed_schedule || !phases[index + 1..].iter().any(|later| later.full_pass) {
            continue;
        }
        let exact = if !phase.request_rate || phase.dynamic || phase.duration.is_some() {
            false
        } else if let Some(counts) = turn_counts {
            counts.is_empty()
                || counts.iter().all(|turns| *turns == 0)
                || counts.iter().all(|turns| *turns == 1)
                || (phase.requests.is_none() && phase.sessions.is_some() && !phase.lookahead)
                || (phase.requests == Some(1)
                    || (phase.concurrency == 1
                        && (turn_order_known
                            || (phase.requests.is_none()
                                && phase.sessions.is_some()
                                && counts.iter().all(|turns| *turns > 1)))))
        } else {
            false
        };
        ensure!(
            exact,
            "sessions: all cannot continue the sampler after phase {:?}: its duration or \
             multi-turn stop depends on scheduler timing or an unknown shuffled terminal root. \
             Remove the duration, use concurrency 1 with sequential sampling, use an \
             all-multi-turn sessions-only predecessor, or use a one-request warmup",
            phase.name
        );
    }
    Ok(())
}

/// Count sampler draws until the first stop binds, including the request-rate
/// issuer's one unused lookahead after a multi-turn session's first turn. A
/// request cap inside a long root still starts only one root; `min(sessions,
/// requests)` would overcount it. The caller validates exactness before a later
/// full pass; other phase shapes retain the single-turn fallback.
#[allow(clippy::too_many_arguments)] // Stop bounds and sampler-order facts have distinct domains.
pub fn draws_for_phase_stop(
    start: u64,
    sessions: Option<u64>,
    requests: Option<u64>,
    turn_counts: Option<&[u32]>,
    turn_order_known: bool,
    concurrency: u64,
    lookahead: bool,
    _rate_gated: bool,
) -> u64 {
    if sessions.is_none() && requests.is_none() {
        return 0;
    }
    let fallback = |turn_counts: Option<&[u32]>| {
        if requests == Some(1) && turn_counts.is_some() {
            1
        } else {
            match (sessions, requests) {
                (Some(sessions), Some(requests)) => sessions.min(requests),
                (Some(sessions), None) => sessions,
                (None, Some(requests)) => requests,
                (None, None) => 0,
            }
        }
    };
    let Some(turn_counts) = turn_counts else {
        return fallback(None);
    };
    if turn_counts.is_empty() || turn_counts.iter().all(|turns| *turns == 0) {
        return 0;
    }
    if turn_order_known && concurrency != 1 || !turn_order_known && requests == Some(1) {
        return fallback(Some(turn_counts));
    }
    if !turn_order_known {
        if concurrency == 1
            && requests.is_none()
            && sessions.is_some()
            && turn_counts.iter().all(|turns| *turns > 1)
        {
            return sessions.unwrap_or(0) + u64::from(lookahead);
        }
        return fallback(Some(turn_counts));
    }
    let session_limit = sessions.unwrap_or(u64::MAX);
    let Some(request_limit) = requests else {
        if session_limit == 0 {
            return u64::from(lookahead);
        }
        let last_turns = turn_counts[(start + session_limit - 1) as usize % turn_counts.len()];
        return session_limit + u64::from(lookahead && last_turns > 1);
    };
    if request_limit == 0 {
        return u64::from(lookahead);
    }
    let corpus = turn_counts.len() as u64;
    let cycle_turns = turn_counts
        .iter()
        .map(|turns| u64::from(*turns))
        .sum::<u64>();
    let full_cycles = ((request_limit - 1) / cycle_turns).min(session_limit / corpus);
    let mut draws = full_cycles * corpus;
    let mut issued = full_cycles * cycle_turns;
    let mut issued_before_last = 0_u64;
    let mut last_turns = 0_u32;
    for turns in turn_counts
        .iter()
        .cycle()
        .skip((start + draws) as usize % turn_counts.len())
        .take(turn_counts.len())
    {
        if draws >= session_limit || issued >= request_limit {
            break;
        }
        issued_before_last = issued;
        last_turns = *turns;
        draws += 1;
        issued = issued.saturating_add(u64::from(*turns));
    }
    if last_turns == 0 && draws > 0 {
        last_turns = turn_counts[(start + draws - 1) as usize % turn_counts.len()];
        issued_before_last = issued.saturating_sub(u64::from(last_turns));
    }
    if draws == 0 {
        return u64::from(lookahead);
    }
    let first_turn_completes_sending = issued_before_last.saturating_add(1) >= request_limit
        || (draws >= session_limit && last_turns == 1);
    draws + u64::from(lookahead && !first_turn_completes_sending)
}

#[derive(Default)]
struct PendingCoordinatorPhase {
    started_workers: std::collections::BTreeSet<usize>,
    finished_workers: std::collections::BTreeSet<usize>,
    end_timestamp_ns: Option<i64>,
    sidecars: Option<Vec<std::rc::Rc<dyn ScheduledPhaseSidecar>>>,
    started: bool,
    finished: bool,
    start_acks: Vec<tokio::sync::oneshot::Sender<Result<(), String>>>,
    finish_acks: Vec<tokio::sync::oneshot::Sender<Result<(), String>>>,
}

#[derive(Debug, thiserror::Error)]
#[error("worker {worker_id} retired with a panic or execution failure")]
struct WorkerRetirementFailure {
    worker_id: usize,
}

/// Main-thread owner of every real sidecar. Worker proxies start a phase only
/// after every shard has reached its START and the real START has completed.
/// Warmup finish additionally requires the all-shard drain and real finish;
/// non-warmup finish stays detached so seamless successors can overlap.
struct CoordinatorSidecarBridge {
    workers: usize,
    retired_workers: std::collections::BTreeSet<usize>,
    sidecar_sets: aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets,
    phases: std::collections::BTreeMap<usize, PendingCoordinatorPhase>,
    clock: std::rc::Rc<dyn Clock>,
    cancellation: Option<RunCancellation>,
    // Acknowledgements clone this string; terminal composition uses the typed error.
    first_error: Option<String>,
    first_error_cause: Option<anyhow::Error>,
}

impl CoordinatorSidecarBridge {
    fn new(
        workers: usize,
        sidecar_sets: aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets,
        clock: std::rc::Rc<dyn Clock>,
        cancellation: Option<RunCancellation>,
    ) -> Self {
        Self {
            workers,
            retired_workers: std::collections::BTreeSet::new(),
            sidecar_sets,
            phases: std::collections::BTreeMap::new(),
            clock,
            cancellation,
            first_error: None,
            first_error_cause: None,
        }
    }

    fn reply(
        acknowledgements: Vec<tokio::sync::oneshot::Sender<Result<(), String>>>,
        result: &Result<(), String>,
    ) {
        for acknowledgement in acknowledgements {
            let _ = acknowledgement.send(result.clone());
        }
    }

    fn record_error(&mut self, error: String) {
        self.record_typed_error(anyhow!(error));
    }

    fn record_typed_error(&mut self, error: anyhow::Error) {
        if self.first_error.is_none() {
            self.first_error = Some(format!("{error:#}"));
            self.first_error_cause = Some(error);
        }
        if let Some(cancellation) = &self.cancellation {
            cancellation.cancel();
        }
    }

    async fn on_start(
        &mut self,
        event: aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
    ) {
        let phase_index = event.phase_index;
        let phase = self.phases.entry(phase_index).or_default();
        phase.started_workers.insert(event.worker_id);
        if let Some(acknowledge) = event.acknowledge {
            phase.start_acks.push(acknowledge);
        }
        self.drive_ready().await;
    }

    async fn on_finish(
        &mut self,
        event: aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
    ) {
        let phase_index = event.phase_index;
        let phase = self.phases.entry(phase_index).or_default();
        phase.end_timestamp_ns = Some(
            phase
                .end_timestamp_ns
                .map_or(event.timestamp_ns, |at| at.max(event.timestamp_ns)),
        );
        phase.finished_workers.insert(event.worker_id);
        if let Some(acknowledge) = event.acknowledge {
            phase.finish_acks.push(acknowledge);
        }
        self.drive_ready().await;
    }

    async fn on_retire(&mut self, worker_id: usize, failed: bool) {
        if failed {
            self.record_typed_error(WorkerRetirementFailure { worker_id }.into());
        }
        self.retired_workers.insert(worker_id);
        self.drive_ready().await;
    }

    fn rendezvous_complete(&self, arrived: &std::collections::BTreeSet<usize>) -> bool {
        (0..self.workers)
            .all(|worker| arrived.contains(&worker) || self.retired_workers.contains(&worker))
    }

    /// Drive every newly satisfiable rendezvous. Only an explicitly successful
    /// retirement reduces membership; failure first poisons every pending
    /// acknowledgement, and worker-result collection retains the original error.
    async fn drive_ready(&mut self) {
        if self.first_error.is_some() {
            self.release_failed_acknowledgements();
            return;
        }
        loop {
            let ready = self.phases.iter().find_map(|(phase_index, phase)| {
                if phase.started
                    && !phase.finished
                    && self.rendezvous_complete(&phase.finished_workers)
                {
                    Some((*phase_index, false))
                } else if !phase.started && self.rendezvous_complete(&phase.started_workers) {
                    Some((*phase_index, true))
                } else {
                    None
                }
            });
            let Some((phase_index, is_start)) = ready else {
                break;
            };
            if is_start {
                self.start_ready(phase_index).await;
            } else {
                self.finish_ready(phase_index).await;
            }
            if self.first_error.is_some() {
                self.release_failed_acknowledgements();
                break;
            }
        }
    }

    fn release_failed_acknowledgements(&mut self) {
        let Some(error) = self.first_error.clone() else {
            return;
        };
        for phase in self.phases.values_mut() {
            Self::reply(std::mem::take(&mut phase.start_acks), &Err(error.clone()));
            Self::reply(std::mem::take(&mut phase.finish_acks), &Err(error.clone()));
        }
    }

    async fn start_ready(&mut self, phase_index: usize) {
        let sidecars = self.sidecar_sets.take(phase_index);
        let result = aiperf_workloads::scheduled_phase::runtime::start_phase_sidecars(
            &sidecars,
            self.clock.as_ref(),
            "sharded scheduled",
        )
        .await
        .map_err(|error| error.to_string());
        if let Err(error) = result {
            self.record_error(error);
        }
        let phase = self.phases.entry(phase_index).or_default();
        if self.first_error.is_none() {
            phase.sidecars = Some(sidecars);
            phase.started = true;
        }
        let result = self.first_error.clone().map_or(Ok(()), Err);
        let acknowledgements = std::mem::take(&mut phase.start_acks);
        Self::reply(acknowledgements, &result);
    }

    async fn finish_ready(&mut self, phase_index: usize) {
        let phase = self.phases.entry(phase_index).or_default();
        let sidecars = phase.sidecars.take().unwrap_or_default();
        let timestamp_ns = phase
            .end_timestamp_ns
            .unwrap_or_else(|| self.clock.now_ns());
        let result = if phase.started {
            aiperf_workloads::scheduled_phase::runtime::finish_phase_sidecars_at(
                &sidecars,
                timestamp_ns,
                "sharded scheduled",
                true,
            )
            .await
            .map_err(|error| error.to_string())
        } else {
            Ok(())
        };
        if let Err(error) = result {
            self.record_error(error);
        }
        let phase = self.phases.entry(phase_index).or_default();
        phase.finished = true;
        let result = self.first_error.clone().map_or(Ok(()), Err);
        let acknowledgements = std::mem::take(&mut phase.finish_acks);
        Self::reply(acknowledgements, &result);
    }

    async fn run(
        mut self,
        mut receiver: tokio::sync::mpsc::UnboundedReceiver<
            aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
        >,
    ) -> Result<()> {
        while let Some(event) = receiver.recv().await {
            match event.kind {
                aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEventKind::Start => {
                    self.on_start(event).await;
                }
                aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEventKind::Finish => {
                    self.on_finish(event).await;
                }
                aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEventKind::Retire { failed } => {
                    self.on_retire(event.worker_id, failed).await;
                }
            }
        }
        // A failed worker can close the channel before its peers' finish events.
        // Every real START still receives its matching cleanup on this thread.
        // Take each unfinished phase's cleanup inputs in the same pass that
        // selects it, so no later lookup can miss and silently skip a FINISH.
        // Nothing else observes `finished` once the channel has closed.
        let clock = &self.clock;
        let unfinished: Vec<_> = self
            .phases
            .iter_mut()
            .filter(|(_, phase)| phase.started && !phase.finished)
            .map(|(phase_index, phase)| {
                phase.finished = true;
                (
                    *phase_index,
                    phase.sidecars.take().unwrap_or_default(),
                    phase.end_timestamp_ns.unwrap_or_else(|| clock.now_ns()),
                )
            })
            .collect();
        for (phase_index, sidecars, timestamp_ns) in unfinished {
            if let Err(error) =
                aiperf_workloads::scheduled_phase::runtime::finish_phase_sidecars_at(
                    &sidecars,
                    timestamp_ns,
                    "sharded scheduled",
                    false,
                )
                .await
            {
                self.record_error(format!("phase {phase_index}: {error}"));
            }
        }
        self.first_error_cause.map_or(Ok(()), Err)
    }
}

struct WorkerSidecarRetirement {
    worker_id: usize,
    sender: tokio::sync::mpsc::UnboundedSender<
        aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
    >,
    armed: bool,
}

impl WorkerSidecarRetirement {
    fn complete(mut self, succeeded: bool) {
        let event = if succeeded {
            aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire_success(
                self.worker_id,
            )
        } else {
            aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire(
                self.worker_id,
            )
        };
        self.armed = false;
        let _ = self.sender.send(event);
    }
}

impl Drop for WorkerSidecarRetirement {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.sender.send(
                aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire(
                    self.worker_id,
                ),
            );
        }
    }
}

/// Run the scheduled pipeline across worker threads and merge their shards.
///
/// Real sidecars stay on the main thread. Run-window collectors retain their
/// single lifecycle; worker-local server-metrics proxies preserve phase barriers,
/// including the all-shard warmup flush/drain acknowledgement.
pub async fn run_sharded_scheduled(
    shared: Arc<ShardedShared>,
    run_window_sidecars: Vec<std::rc::Rc<dyn ScheduledPhaseSidecar>>,
    phase_sidecars: aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets,
    coordinator_clock: std::rc::Rc<dyn Clock>,
    live: Option<crate::capture::execute::sharded_live::ShardedLiveInputs>,
    diagnostics_rx: Option<
        tokio::sync::mpsc::UnboundedReceiver<
            aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent,
        >,
    >,
) -> Result<ScheduledShardOutcome> {
    let workers = shared.workers as usize;
    if workers == 0 {
        bail!("sharded scheduled execution requires at least one worker");
    }

    // Fail closed on the clock-seam invariant this path silently depends on: each
    // worker thread reconstructs a reactor-local `RealClock` from
    // `shared.real_clock_anchor` (a `!Send` `Rc<dyn Clock>` cannot cross the spawn
    // boundary, and a `SimClock`'s virtual time is driven by ONE reactor's pump so
    // it cannot be shared across `W` independent worker reactors). The engine
    // upstream already forces `workers == 1` for a virtual-clock run, so this path
    // must never see a virtual coordinator clock; assert it rather than leave the
    // worker threads to silently run on live wall time under a virtual run.
    ensure!(
        !coordinator_clock.is_virtual(),
        "sharded scheduled execution reached a virtual coordinator clock with workers={workers}; \
         thread-per-core workers reconstruct reactor-local RealClocks and cannot share virtual \
         time — a virtual-clock run must collapse to workers == 1"
    );

    let phase_configs = shared
        .phases
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            let mut config = aiperf_workloads::scheduled_phase::policy::phase_config(
                spec,
                aiperf_workloads::scheduled_phase::policy::phase_seamless_to_next(
                    &shared.phases,
                    index,
                ),
            )?;
            config.phase_index = index;
            // Export origin comes from the lowering's origin map, never from
            // the execution position.
            config.authored_phase_index = shared.authored_phase_indices[index];
            Ok(config)
        })
        .collect::<Result<Vec<_>>>()?;

    let phase_sidecar_presence = std::sync::Arc::new(
        (0..shared.phases.len())
            .map(|phase_index| phase_sidecars.has_sidecars(phase_index))
            .collect::<Vec<_>>(),
    );
    let (coordinator_sidecar_tx, coordinator_sidecar_rx) = tokio::sync::mpsc::unbounded_channel();
    let coordinator_sidecar_task = tokio::task::spawn_local(
        CoordinatorSidecarBridge::new(
            workers,
            phase_sidecars,
            coordinator_clock.clone(),
            shared.cancellation.clone(),
        )
        .run(coordinator_sidecar_rx),
    );

    // Synchronous unbounded sends let worker threads return results without a
    // runtime while the receiver keeps main-thread sidecars progressing.
    let (result_tx, result_rx) =
        tokio::sync::mpsc::unbounded_channel::<(usize, Result<ScheduledShardOutcome>)>();
    // The parent also owns failure retirement: a missing thread or a dropped
    // coordinator must release every phase rendezvous, not just the current one.
    let mut origin_guard =
        aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOriginAbortGuard::new(
            &shared.fixed_schedule_origins,
        );
    let mut marker_guard =
        aiperf_workloads::scheduling::marker_frontier::MarkerFrontierAbortGuard::new(
            &shared.marker_frontiers,
        );
    // Finish every run-window START before a worker can issue its first
    // request. A startup failure cancels admission before the launch as well.
    let mut startup = Ok(());
    let mut started_sidecars = Vec::new();
    for sidecar in &run_window_sidecars {
        match sidecar.start().await {
            Ok(()) => {
                sidecar.on_phase_start(shared.start_ns);
                started_sidecars.push(sidecar);
            }
            Err(error) => {
                startup = Err(error.context("starting sharded scheduled sidecar"));
                break;
            }
        }
    }
    if startup.is_err()
        && let Some(cancellation) = &shared.cancellation
    {
        cancellation.cancel();
    }

    let (handles, launch_startup) = launch_workers(
        workers,
        &shared.fixed_schedule_origins,
        &shared.marker_frontiers,
        |worker_id| {
            let worker_shared = shared.clone();
            let worker_tx = result_tx.clone();
            let coordinator_sidecar_tx = coordinator_sidecar_tx.clone();
            let phase_sidecar_presence = phase_sidecar_presence.clone();
            std::thread::Builder::new()
                .name(format!("aiperf-sched-{worker_id}"))
                .spawn(move || {
                    let retirement = WorkerSidecarRetirement {
                        worker_id,
                        sender: coordinator_sidecar_tx.clone(),
                        armed: true,
                    };
                    let outcome = run_worker_thread(
                        &worker_shared,
                        worker_id,
                        coordinator_sidecar_tx,
                        &phase_sidecar_presence,
                    );
                    // Publish failure before result collection: a panic or
                    // execution error must not satisfy a pending rendezvous.
                    retirement.complete(outcome.is_ok());
                    let _ = worker_tx.send((worker_id, outcome));
                })
                .map_err(|error| {
                    anyhow!("failed to spawn sharded scheduled worker {worker_id}: {error}")
                })
        },
    );
    if startup.is_ok() {
        startup = launch_startup;
    }
    if startup.is_err()
        && let Some(cancellation) = &shared.cancellation
    {
        cancellation.cancel();
    }
    // Retire workers whose spawn failed before they could own a guard. Live
    // workers can then observe startup cancellation instead of waiting for a
    // START participant that never existed.
    for worker_id in handles.len()..workers {
        let _ = coordinator_sidecar_tx.send(
            aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire(worker_id),
        );
    }
    // Drop the main-thread sender so the channel closes once every worker's clone
    // is gone — a worker that panics before sending then surfaces as a short recv.
    drop(result_tx);
    drop(coordinator_sidecar_tx);

    // A partial launch or run-window sidecar failure still owns all launched
    // workers' completion receivers; collect and reconcile each one.
    let collected = collect_worker_results(
        workers,
        shared.live_stats_interval,
        coordinator_clock.clone(),
        live,
        result_rx,
        diagnostics_rx,
        ShardPhaseInputs {
            configs: phase_configs,
            cancellation: shared.cancellation.clone(),
            startup_error: startup.err(),
        },
    )
    .await;
    let end_ns = match &collected {
        Ok((_, end_ns)) => *end_ns,
        Err(error) => error
            .downcast_ref::<ScheduledOutputCleanup>()
            .and_then(|cleanup| cleanup.observed_end_ns)
            .unwrap_or_else(|| coordinator_clock.now_ns()),
    };
    for sidecar in &started_sidecars {
        sidecar.on_phase_end(end_ns);
    }
    let mut cleanup = Ok(());
    for sidecar in started_sidecars {
        cleanup = crate::kernel::shutdown::finish_with_shutdown(
            cleanup,
            sidecar.finish().await,
            "sharded scheduled sidecar",
        );
    }
    for handle in handles {
        cleanup = crate::kernel::shutdown::finish_with_shutdown(
            cleanup,
            handle
                .join()
                .map_err(|_| anyhow!("a sharded scheduled worker thread panicked")),
            "sharded scheduled worker thread",
        );
    }
    let sidecar_result = coordinator_sidecar_task
        .await
        .map_err(|_| anyhow!("the coordinator sidecar bridge panicked"))
        .and_then(|result| result);
    cleanup = crate::kernel::shutdown::finish_with_shutdown(
        cleanup,
        sidecar_result,
        "coordinator sidecar bridge",
    );

    let outcome = match collected {
        Ok((shards, end_ns)) => {
            merge_shards(shards, cleanup, workers, None, Some(end_ns), None).await
        }
        Err(error) => crate::kernel::shutdown::finish_with_shutdown(
            Err(error),
            cleanup,
            "sharded scheduled coordinator",
        ),
    }?;
    origin_guard.complete();
    marker_guard.complete();
    Ok(outcome)
}

/// Output of one off-thread exact live-summary job: the computed summary (or
/// `Err(())` if the compute panicked) plus the owned as-of-tick accumulator,
/// which the coordinator always takes back so no history is lost on a failure.
type SummaryJobOutput = (Result<LiveTickSummary, ()>, MetricsAccumulator);

/// Run one exact cumulative live summary on the blocking pool, off the
/// coordinator's issuance thread: both live drivers `select!` on the returned
/// handle, so heartbeat merges and dispatch timers keep polling while the
/// `O(rows)` export computes. The job owns the as-of-tick accumulator — no
/// lock, `Rc`, or borrow of coordinator state crosses into it — and returns it
/// together with the summary so the coordinator restores the fold exactly
/// once. At most one job is in flight per run (the drivers coalesce ticks
/// that arrive mid-compute into one fresh snapshot when the job lands).
/// `catch_unwind` keeps a compute panic from destroying the accumulator: the
/// final drain can still publish the exact state.
fn spawn_summary_job(snapshot: MetricsAccumulator) -> tokio::task::JoinHandle<SummaryJobOutput> {
    tokio::task::spawn_blocking(move || {
        let summary = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(any(test, feature = "test-util"))]
            test_summary_gate::park();
            LiveTickSummary::compute(&snapshot)
        }))
        .map_err(|_| ());
        (summary, snapshot)
    })
}

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod test_summary_gate {
    //! Process-global hook steering the FIRST summary job spawned after
    //! installation: `Park` blocks it on the blocking-pool thread until the
    //! test releases it (proving the coordinator keeps polling ticks,
    //! heartbeats, and dispatch while an exact summary computes off-thread);
    //! `Panic` makes the job panic inside the compute guard (proving the
    //! accumulator is restored and the run stays exact). Only the first job
    //! is steered (the slot is taken on first use); later jobs run straight
    //! through. `publications` counts off-thread tick summaries the drivers
    //! actually consumed and handed to the writer (a coordinator-side
    //! happens-before, unlike any job-body flag), so a test can wait for an
    //! actual publication rather than assuming a synchronous tick publish. Tests that install the gate or read exact counts run
    //! under `crate::runtime::test_isolation::ran_in_child` (process-global state) and
    //! drop the returned `Gate` on every exit path — dropping `release`
    //! releases a parked job, so a failed assertion can never wedge the
    //! blocking pool.
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Mutex, OnceLock};

    /// Test-side handle for [`install`]: `entered` resolves once the first
    /// job is parked; sending on — or dropping — `release` lets it resume.
    pub struct Gate {
        pub entered: Receiver<()>,
        pub release: Sender<()>,
    }

    enum Mode {
        Park {
            entered: Sender<()>,
            release: Receiver<()>,
        },
        Panic,
    }

    static SLOT: OnceLock<Mutex<Option<Mode>>> = OnceLock::new();
    static SPAWNS: AtomicUsize = AtomicUsize::new(0);
    static PUBLICATIONS: AtomicUsize = AtomicUsize::new(0);

    /// Park the first summary job spawned after this call until released.
    pub fn install() -> Gate {
        let (entered_tx, entered_rx) = channel();
        let (release_tx, release_rx) = channel();
        *SLOT.get_or_init(|| Mutex::new(None)).lock().unwrap() = Some(Mode::Park {
            entered: entered_tx,
            release: release_rx,
        });
        Gate {
            entered: entered_rx,
            release: release_tx,
        }
    }

    /// Make the first summary job spawned after this call panic inside the
    /// job's unwind guard.
    pub fn install_panic() {
        *SLOT.get_or_init(|| Mutex::new(None)).lock().unwrap() = Some(Mode::Panic);
    }

    /// How many summary jobs were spawned in this process (only the first is
    /// steered by the gate).
    pub fn spawns() -> usize {
        SPAWNS.load(Ordering::SeqCst)
    }

    /// How many off-thread tick summaries the drivers actually CONSUMED and
    /// published in this process. Unlike a job-body flag, this increments only
    /// after the coordinator's completion arm ran and the snapshot was handed
    /// to the writer, so observing it establishes the publication
    /// happens-before a test needs.
    pub fn publications() -> usize {
        PUBLICATIONS.load(Ordering::SeqCst)
    }

    pub(super) fn ack(published: bool) {
        if published {
            PUBLICATIONS.fetch_add(1, Ordering::SeqCst);
        }
    }

    pub(super) fn park() {
        SPAWNS.fetch_add(1, Ordering::SeqCst);
        let mode = SLOT.get().and_then(|slot| slot.lock().unwrap().take());
        match mode {
            Some(Mode::Park { entered, release }) => {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Some(Mode::Panic) => panic!("injected live-summary compute panic"),
            None => {}
        }
    }
}

/// Keep the reactor-local control plane progressing while worker threads run.
/// Separated from spawning so injected-clock tests can force either channel
/// ordering, including cancellation completing before any display tick.
/// Present a `Centralized` run's shard live updates, which no result loop
/// consumes there (the independent path's coordinator does this inside
/// [`collect_worker_results`]): absorb each shard's update, publish the
/// live tables on the live interval, and once `done` fires drain what is
/// queued and publish the final state.
pub async fn drive_centralized_live(
    live_interval: std::time::Duration,
    coordinator_clock: std::rc::Rc<dyn Clock>,
    mut live: crate::capture::execute::sharded_live::ShardedLiveInputs,
    mut done: tokio::sync::oneshot::Receiver<()>,
    processor_live: Option<(
        Arc<crate::capture::execute::worker_group_live::WorkerGroupLiveObserver>,
        usize,
        i64,
    )>,
) {
    let live_interval_ns = i64::try_from(live_interval.as_nanos())
        .unwrap_or(i64::MAX)
        .max(1);
    let mut next_publish_ns = coordinator_clock.now_ns().saturating_add(live_interval_ns);
    let mut is_closed = false;
    // At most one exact live-summary job runs on the blocking pool; a tick
    // that arrives while it computes coalesces into one fresh snapshot taken
    // as soon as the job lands (never a queue of stale work).
    let mut pending_summary: Option<(i64, tokio::task::JoinHandle<SummaryJobOutput>)> = None;
    let mut summary_refresh = false;
    loop {
        let publish_tick = coordinator_clock
            .clone()
            .sleep(next_publish_ns.saturating_sub(coordinator_clock.now_ns()));
        let summary_result = async {
            match pending_summary.as_mut() {
                Some((_, handle)) => handle.await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = &mut done => break,
            update = live.rx.recv(), if !is_closed => match update {
                Some(update) => {
                    let now = coordinator_clock.now_ns();
                    if let Some((observer, workers, origin_ns)) = &processor_live
                        && update.shard_id < *workers
                    {
                        observer.absorb_processor(&update, now.saturating_sub(*origin_ns), now);
                    }
                    if let Some(presentation) = live.presentation.as_mut() {
                        presentation.absorb_update(update, now);
                    }
                }
                None => is_closed = true,
            },
            result = summary_result => {
                #[expect(clippy::expect_used, reason = "invariant: the summary arm is enabled only while a job is pending")]
                let (now, _) = pending_summary
                    .take()
                    .expect("summary arm polls only a pending job");
                if let Some(presentation) = live.presentation.as_mut() {
                    match result {
                        Ok((Ok(summary), snapshot)) => {
                            // Restore BEFORE publishing so the fold is whole
                            // even if the publish is what observes it next.
                            presentation.restore_metrics_snapshot(snapshot);
                            let _published = presentation.publish_computed_summary(now, summary);
                            // Test-only publication acknowledgment: the
                            // coordinator actually consumed the job and handed
                            // the snapshot to the writer.
                            #[cfg(any(test, feature = "test-util"))]
                            test_summary_gate::ack(_published);
                        }
                        // The compute failed but the accumulator survived:
                        // restore it so the next tick and the final drain
                        // stay exact.
                        Ok((Err(()), snapshot)) => {
                            tracing::warn!("live metrics summary compute failed; the next tick retries");
                            presentation.restore_metrics_snapshot(snapshot);
                        }
                        // The job itself was lost (blocking-pool abort): the
                        // pre-tick cumulative fold went with it, so poison
                        // live metrics publishing rather than fabricating a
                        // partial "cumulative" state from later deltas.
                        Err(error) => {
                            tracing::warn!(%error, "live metrics summary task failed; live metrics publishing is disabled for this run");
                            presentation.poison_metrics_summary();
                        }
                    }
                }
                if summary_refresh {
                    summary_refresh = false;
                    if let Some(presentation) = live.presentation.as_mut()
                        && let Some(snapshot) = presentation.take_metrics_snapshot()
                    {
                        pending_summary =
                            Some((coordinator_clock.now_ns(), spawn_summary_job(snapshot)));
                    }
                }
            }
            () = publish_tick => {
                let now = coordinator_clock.now_ns();
                if pending_summary.is_some() {
                    summary_refresh = true;
                } else if let Some(presentation) = live.presentation.as_mut() {
                    // Exact stores offload the summary to the blocking pool; a
                    // sketch store (or an already-poisoned fold) keeps the
                    // synchronous in-place publish at the same cadence.
                    match presentation.take_metrics_snapshot() {
                        Some(snapshot) => {
                            pending_summary = Some((now, spawn_summary_job(snapshot)));
                        }
                        None => {
                            presentation.publish_metrics(now);
                        }
                    }
                }
                next_publish_ns = now.saturating_add(live_interval_ns);
            }
        }
    }
    // The final cut is frozen at the done/closed observation, BEFORE the
    // recovery await, so a slow in-flight summary cannot stretch the run's
    // recorded end.
    let end_ns = coordinator_clock.now_ns();
    // A still-running summary job owns the cumulative accumulator: recover it
    // before the final drain so the synchronous final publish sees every
    // record. Its as-of-tick summary is stale against the final cut and is
    // never published over it. The await is bounded by one compute. A lost
    // job poisons live metrics publishing rather than fabricating a partial
    // fold.
    if let Some((_, handle)) = pending_summary.take() {
        match handle.await {
            Ok((_, snapshot)) => {
                if let Some(presentation) = live.presentation.as_mut() {
                    presentation.restore_metrics_snapshot(snapshot);
                }
            }
            Err(error) => {
                tracing::warn!(%error, "live metrics summary task failed; live metrics publishing is disabled for this run");
                if let Some(presentation) = live.presentation.as_mut() {
                    presentation.poison_metrics_summary();
                }
            }
        }
    }
    while let Ok(update) = live.rx.try_recv() {
        if let Some((observer, workers, origin_ns)) = &processor_live
            && update.shard_id < *workers
        {
            observer.absorb_processor(&update, end_ns.saturating_sub(*origin_ns), end_ns);
        }
        if let Some(presentation) = live.presentation.as_mut() {
            presentation.absorb_update(update, end_ns);
        }
    }
    if let Some(presentation) = live.presentation.as_mut() {
        presentation.finish(end_ns);
        presentation.publish_metrics(end_ns);
    }
}

struct ShardPhaseInputs {
    configs: Vec<aiperf_workloads::timing::PhaseConfig>,
    cancellation: Option<RunCancellation>,
    startup_error: Option<anyhow::Error>,
}

#[allow(clippy::too_many_arguments)]
async fn collect_worker_results(
    workers: usize,
    live_interval: std::time::Duration,
    coordinator_clock: std::rc::Rc<dyn Clock>,
    live: Option<crate::capture::execute::sharded_live::ShardedLiveInputs>,
    mut result_rx: tokio::sync::mpsc::UnboundedReceiver<(usize, Result<ScheduledShardOutcome>)>,
    mut diagnostics_rx: Option<
        tokio::sync::mpsc::UnboundedReceiver<
            aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent,
        >,
    >,
    phases: ShardPhaseInputs,
) -> Result<(Vec<Option<Result<ScheduledShardOutcome>>>, i64)> {
    let ShardPhaseInputs {
        configs: phase_configs,
        cancellation,
        startup_error,
    } = phases;
    let mut diagnostics =
        crate::phase::phase_runtime::ShardedPhaseDiagnostics::new(workers, phase_configs);
    let mut shards: Vec<Option<Result<ScheduledShardOutcome>>> =
        (0..workers).map(|_| None).collect();
    let mut received = 0usize;
    let mut collection_error = None;
    let mut extra_shards = Vec::new();

    // Cross-shard live coordinator state (`crate::runtime::execute`): the latest
    // heartbeat and phase state per shard id (latest-wins) for the distributed
    // worker-group sink, and the duplex `ShardedPresentation` publisher. `None`
    // throughout when `live` is `None` (no live consumer attached at all).
    let mut live = live;
    let worker_group_sink = live
        .as_ref()
        .and_then(|inputs| inputs.worker_group_sink.clone());
    #[cfg(any(test, feature = "test-util"))]
    let force_results_first = live
        .as_ref()
        .is_some_and(|inputs| inputs.force_results_first());
    let mut shard_heartbeats: Vec<
        Option<aiperf_core::model::distributed::heartbeat::MetricsHeartbeat>,
    > = (0..workers).map(|_| None).collect();
    let mut shard_phases: Vec<ShardPhaseStates> =
        (0..workers).map(|_| ShardPhaseStates::new()).collect();
    let mut shard_facts: Vec<crate::capture::execute::sharded_live::ShardFacts> =
        (0..workers).map(|_| Default::default()).collect();
    let timeline = live
        .as_ref()
        .map(|inputs| inputs.timeline)
        .unwrap_or_default();
    let live_interval_ns = i64::try_from(live_interval.as_nanos())
        .unwrap_or(i64::MAX)
        .max(1);
    let mut next_publish_ns = coordinator_clock.now_ns().saturating_add(live_interval_ns);
    let mut heartbeat_closed = false;
    // At most one exact live-summary job runs on the blocking pool; a tick
    // that arrives while it computes coalesces into one fresh snapshot taken
    // as soon as the job lands (never a queue of stale work).
    let mut pending_summary: Option<(i64, tokio::task::JoinHandle<SummaryJobOutput>)> = None;
    let mut summary_refresh = false;
    let live_is_enabled = live
        .as_ref()
        .is_some_and(|inputs| inputs.presentation.is_some());

    let stall_config = match aiperf_workloads::timing::phase::progress_stall_config() {
        Ok(config) => config,
        Err(error) => {
            collection_error = Some(error.into());
            if let Some(cancellation) = &cancellation {
                cancellation.cancel();
            }
            // Invalid configuration still fails, after reachable worker owners
            // have returned their capabilities and been explicitly reconciled.
            aiperf_workloads::timing::ProgressStallConfig {
                timeout_ns: 0,
                ..Default::default()
            }
        }
    };
    // Distributed worker groups defer policy to the controller's global reducer.
    let is_stall_enabled = !coordinator_clock.is_virtual()
        && stall_config.timeout_ns > 0
        && worker_group_sink.is_none()
        && cancellation.is_some()
        && aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_none();
    let mut watchdog = aiperf_workloads::timing::ProgressStallWatchdog::new(stall_config);
    let mut stall_abort = None;
    let mut next_stall_ns = coordinator_clock
        .now_ns()
        .saturating_add(stall_config.check_interval_ns);

    while received < workers {
        // Constructed fresh each loop iteration so its mutable borrow of `live`
        // never outlives one `select!` poll; `std::future::pending()` never
        // resolves, so absent or closed heartbeat receivers cannot busy-spin.
        let heartbeat_fut = async {
            #[cfg(any(test, feature = "test-util"))]
            if force_results_first {
                return std::future::pending().await;
            }
            match live.as_mut() {
                Some(inputs) if !heartbeat_closed => inputs.rx.recv().await,
                _ => std::future::pending().await,
            }
        };
        let publish_tick = async {
            if live_is_enabled {
                coordinator_clock
                    .clone()
                    .sleep(next_publish_ns.saturating_sub(coordinator_clock.now_ns()))
                    .await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        let stall_tick = async {
            if is_stall_enabled
                && stall_abort.is_none()
                && cancellation
                    .as_ref()
                    .is_some_and(|source| !source.is_cancelled())
            {
                coordinator_clock
                    .clone()
                    .sleep(next_stall_ns.saturating_sub(coordinator_clock.now_ns()))
                    .await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        let diagnostics_fut = async {
            match diagnostics_rx.as_mut() {
                Some(rx) => rx.recv().await,
                None => std::future::pending().await,
            }
        };
        let summary_fut = async {
            match pending_summary.as_mut() {
                Some((_, handle)) => handle.await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            () = stall_tick => {
                let now = coordinator_clock.now_ns();
                let snapshots = crate::capture::execute::sharded_live::progress_stall_snapshots(&shard_facts);
                // Shards run in this process, so the process-wide counter is
                // the whole run's streamed-activity signal.
                let stream_progress = [aiperf_workloads::timing::StreamProgressSample {
                    source_id: 0,
                    chunks_received: aiperf_core::model::exchange::measure::STREAM_PROGRESS.received(),
                }];
                if let Some(abort) = watchdog.check_aggregate(now, &snapshots, &stream_progress) {
                    if let Some(source) = &cancellation { source.cancel(); }
                    stall_abort = Some(abort);
                }
                next_stall_ns = now.saturating_add(stall_config.check_interval_ns);
            }
            event = diagnostics_fut => {
                match event {
                    Some(event) => diagnostics.observe(event),
                    None => diagnostics_rx = None,
                }
            }
            result = result_rx.recv() => {
                match result {
                    Some((worker_id, outcome)) => {
                        if outcome.is_err()
                            && let Some(cancellation) = &cancellation
                        {
                            cancellation.cancel();
                        }
                        match shards.get_mut(worker_id) {
                            Some(slot) if slot.is_none() => {
                                *slot = Some(outcome);
                                received += 1;
                            }
                            _ => {
                                // Never replace/drop a valid peer or an excess
                                // closed owner while diagnosing the census fault.
                                extra_shards.push(Some(outcome));
                                collection_error.get_or_insert_with(|| anyhow!(
                                    "sharded scheduled worker {worker_id} reported a duplicate or out-of-range shard"
                                ));
                                if let Some(cancellation) = &cancellation { cancellation.cancel(); }
                            }
                        }
                    }
                    None => {
                        collection_error.get_or_insert_with(|| anyhow!(
                            "a sharded scheduled worker exited before delivering its shard \
                             ({received}/{workers} received) — a worker thread panicked"
                        ));
                        break;
                    },
                }
            }
            heartbeat = heartbeat_fut => {
                match heartbeat {
                    Some(update) => {
                        if let Some(slot) = shard_heartbeats.get_mut(update.shard_id) {
                            *slot = Some(update.heartbeat);
                        }
                        if let Some(slot) = shard_phases.get_mut(update.shard_id) {
                            *slot = update.phases;
                        }
                        if let Some(slot) = shard_facts.get_mut(update.shard_id) {
                            *slot = update.facts.clone();
                        }
                        let now = coordinator_clock.now_ns();
                        if let (Some(presentation), Some(update_presentation)) = (
                            live.as_mut().and_then(|inputs| inputs.presentation.as_mut()),
                            update.presentation,
                        ) {
                            presentation.absorb(update.shard_id, update.facts, update_presentation, now);
                        }
                        offer_worker_group_observation(
                            worker_group_sink.as_ref(),
                            &shard_heartbeats,
                            &shard_phases,
                            &shard_facts,
                            &timeline,
                            now,
                        );
                    }
                    // The sending side closed (every shard thread has dropped its
                    // `ShardLiveHandle`/channel clone, e.g. all shards finished).
                    // Stop polling it.
                    None => heartbeat_closed = true,
                }
            }
            () = publish_tick => {
                let now = coordinator_clock.now_ns();
                if pending_summary.is_some() {
                    summary_refresh = true;
                } else if let Some(presentation) =
                    live.as_mut().and_then(|inputs| inputs.presentation.as_mut())
                {
                    // Exact stores offload the summary to the blocking pool; a
                    // sketch store (or an already-poisoned fold) keeps the
                    // synchronous in-place publish at the same cadence.
                    match presentation.take_metrics_snapshot() {
                        Some(snapshot) => {
                            pending_summary = Some((now, spawn_summary_job(snapshot)));
                        }
                        None => {
                            presentation.publish_metrics(now);
                        }
                    }
                }
                next_publish_ns = now.saturating_add(live_interval_ns);
            }
            summary = summary_fut => {
                #[expect(clippy::expect_used, reason = "invariant: the summary arm is enabled only while a job is pending")]
                let (now, _) = pending_summary
                    .take()
                    .expect("summary arm polls only a pending job");
                if let Some(presentation) =
                    live.as_mut().and_then(|inputs| inputs.presentation.as_mut())
                {
                    match summary {
                        Ok((Ok(summary), snapshot)) => {
                            // Restore BEFORE publishing so the fold is whole
                            // even if the publish is what observes it next.
                            presentation.restore_metrics_snapshot(snapshot);
                            let _published = presentation.publish_computed_summary(now, summary);
                            // Test-only publication acknowledgment: the
                            // coordinator actually consumed the job and handed
                            // the snapshot to the writer.
                            #[cfg(any(test, feature = "test-util"))]
                            test_summary_gate::ack(_published);
                        }
                        // The compute failed but the accumulator survived:
                        // restore it so the next tick and the final drain
                        // stay exact.
                        Ok((Err(()), snapshot)) => {
                            tracing::warn!("live metrics summary compute failed; the next tick retries");
                            presentation.restore_metrics_snapshot(snapshot);
                        }
                        // The job itself was lost (blocking-pool abort): the
                        // pre-tick cumulative fold went with it, so poison
                        // live metrics publishing rather than fabricating a
                        // partial "cumulative" state from later deltas.
                        Err(error) => {
                            tracing::warn!(%error, "live metrics summary task failed; live metrics publishing is disabled for this run");
                            presentation.poison_metrics_summary();
                        }
                    }
                }
                if summary_refresh {
                    summary_refresh = false;
                    if let Some(presentation) =
                        live.as_mut().and_then(|inputs| inputs.presentation.as_mut())
                        && let Some(snapshot) = presentation.take_metrics_snapshot()
                    {
                        pending_summary =
                            Some((coordinator_clock.now_ns(), spawn_summary_job(snapshot)));
                    }
                }
            }
        }
    }

    // The final cut is frozen at the results/closed observation, BEFORE the
    // recovery await, so a slow in-flight summary cannot stretch the run's
    // recorded end.
    let end_ns = coordinator_clock.now_ns();
    // A still-running summary job owns the cumulative accumulator: recover it
    // before the final drain so the synchronous final publish sees every
    // record. Its as-of-tick summary is stale against the final cut and is
    // never published over it. The await is bounded by one compute. A lost
    // job poisons live metrics publishing rather than fabricating a partial
    // fold.
    if let Some((_, handle)) = pending_summary.take() {
        match handle.await {
            Ok((_, snapshot)) => {
                if let Some(presentation) = live
                    .as_mut()
                    .and_then(|inputs| inputs.presentation.as_mut())
                {
                    presentation.restore_metrics_snapshot(snapshot);
                }
            }
            Err(error) => {
                tracing::warn!(%error, "live metrics summary task failed; live metrics publishing is disabled for this run");
                if let Some(presentation) = live
                    .as_mut()
                    .and_then(|inputs| inputs.presentation.as_mut())
                {
                    presentation.poison_metrics_summary();
                }
            }
        }
    }
    // A shard sends its forced terminal heartbeat before reporting its result,
    // but select may observe every result first. Drain those queued updates and
    // offer their fully merged state before the terminal finish.
    if let Some(inputs) = live.as_mut() {
        drain_and_offer_worker_group_observation(
            &mut inputs.rx,
            worker_group_sink.as_ref(),
            &mut shard_heartbeats,
            &mut shard_phases,
            &mut shard_facts,
            &timeline,
            inputs.presentation.as_mut(),
            end_ns,
        );
    } else {
        offer_worker_group_observation(
            worker_group_sink.as_ref(),
            &shard_heartbeats,
            &shard_phases,
            &shard_facts,
            &timeline,
            end_ns,
        );
    }
    // Always offer the post-drain cumulative snapshot, independent of display
    // cadence and of which select arm won the cancellation/results race.
    if let Some(presentation) = live
        .as_mut()
        .and_then(|inputs| inputs.presentation.as_mut())
    {
        presentation.finish(end_ns);
        presentation.publish_metrics(end_ns);
    }
    if let Some(sink) = worker_group_sink
        && shard_heartbeats.iter().all(Option::is_some)
        && let Some(observation) = merge_worker_group_observation(
            &shard_heartbeats,
            &shard_phases,
            &shard_facts,
            crate::capture::execute::sharded_live::ProgressInstant {
                timeline: &timeline,
                now_wall: timeline.wall_ns(end_ns),
            },
            end_ns,
        )
    {
        sink.finish(observation);
    }
    if let Some(rx) = diagnostics_rx.as_mut() {
        while let Ok(event) = rx.try_recv() {
            diagnostics.observe(event);
        }
    }
    diagnostics.finish();
    // All queued handoffs participate in census, even if the final expected
    // result won select before a duplicate/excess closed owner was observed.
    while let Ok((worker_id, outcome)) = result_rx.try_recv() {
        extra_shards.push(Some(outcome));
        collection_error.get_or_insert_with(|| {
            anyhow!("sharded scheduled worker {worker_id} reported an excess shard")
        });
    }
    shards.extend(extra_shards);
    let abort = stall_abort.map(|abort| {
        aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(&abort)
    });
    if collection_error.is_some() || startup_error.is_some() || abort.is_some() {
        return match merge_shards(
            shards,
            collection_error.map_or(Ok(()), Err),
            workers,
            startup_error,
            Some(end_ns),
            abort,
        )
        .await
        {
            Err(error) => Err(error),
            Ok(_) => Err(anyhow!("failed scheduled census unexpectedly succeeded")),
        };
    }
    Ok((shards, end_ns))
}

#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::expect_used,
    reason = "invariant: DistributedWorkerGroupLiveSink::offer calls the heartbeat builder at most once"
)]
fn offer_worker_group_observation(
    sink: Option<&Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>>,
    shard_heartbeats: &[Option<aiperf_core::model::distributed::heartbeat::MetricsHeartbeat>],
    shard_phases: &[ShardPhaseStates],
    shard_facts: &[crate::capture::execute::sharded_live::ShardFacts],
    timeline: &crate::capture::execute::live_presentation::LiveTimeline,
    observed_at_ns: i64,
) {
    if shard_heartbeats.iter().all(Option::is_some)
        && let Some(sink) = sink
        && let Some(observation) = merge_worker_group_observation(
            shard_heartbeats,
            shard_phases,
            shard_facts,
            crate::capture::execute::sharded_live::ProgressInstant {
                timeline,
                now_wall: timeline.wall_ns(observed_at_ns),
            },
            observed_at_ns,
        )
    {
        // The coordinator already gates this offer on its own display cadence,
        // so the merged heartbeat is materialized eagerly here.
        // The sink contract calls the builder at most once, so move the merged
        // heartbeat out through a one-shot `Option` instead of cloning it.
        let mut heartbeat = Some(observation.heartbeat);
        let records_folded = observation.records_folded;
        sink.offer(
            observed_at_ns,
            observation.phases,
            records_folded,
            &mut || {
                heartbeat.take().expect(
                    "DistributedWorkerGroupLiveSink::offer calls the heartbeat builder at most once",
                )
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn drain_and_offer_worker_group_observation(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<ShardLiveUpdate>,
    sink: Option<&Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>>,
    shard_heartbeats: &mut [Option<aiperf_core::model::distributed::heartbeat::MetricsHeartbeat>],
    shard_phases: &mut [ShardPhaseStates],
    shard_facts: &mut [crate::capture::execute::sharded_live::ShardFacts],
    timeline: &crate::capture::execute::live_presentation::LiveTimeline,
    mut presentation: Option<&mut crate::capture::execute::sharded_live::ShardedPresentation>,
    observed_at_ns: i64,
) {
    while let Ok(update) = rx.try_recv() {
        if let Some(slot) = shard_heartbeats.get_mut(update.shard_id) {
            *slot = Some(update.heartbeat);
        }
        if let Some(slot) = shard_phases.get_mut(update.shard_id) {
            *slot = update.phases;
        }
        if let Some(slot) = shard_facts.get_mut(update.shard_id) {
            *slot = update.facts.clone();
        }
        if let (Some(presentation), Some(update_presentation)) =
            (presentation.as_deref_mut(), update.presentation)
        {
            presentation.absorb(
                update.shard_id,
                update.facts,
                update_presentation,
                observed_at_ns,
            );
        }
    }
    offer_worker_group_observation(
        sink,
        shard_heartbeats,
        shard_phases,
        shard_facts,
        timeline,
        observed_at_ns,
    );
}

/// Launch every participant or retire all phase rendezvous before returning.
/// The injected launcher also exercises failure without exhausting OS resources.
fn launch_workers<T>(
    workers: usize,
    origins: &std::collections::HashMap<
        usize,
        Arc<aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin>,
    >,
    marker_frontiers: &aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers,
    mut launch: impl FnMut(usize) -> Result<T>,
) -> (Vec<T>, Result<()>) {
    let mut guard =
        aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOriginAbortGuard::new(origins);
    let mut marker_guard =
        aiperf_workloads::scheduling::marker_frontier::MarkerFrontierAbortGuard::new(
            marker_frontiers,
        );
    let mut handles = Vec::with_capacity(workers);
    for worker_id in 0..workers {
        match launch(worker_id) {
            Ok(handle) => handles.push(handle),
            Err(error) => return (handles, Err(error)),
        }
    }
    guard.complete();
    marker_guard.complete();
    (handles, Ok(()))
}

/// Guard initialization as well as execution; the async shard guard cannot run
/// until the worker's runtime and LocalSet have already been constructed.
fn run_initialized_worker<R>(
    origins: &std::collections::HashMap<
        usize,
        Arc<aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin>,
    >,
    marker_frontiers: &aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers,
    initialize: impl FnOnce() -> Result<R>,
    execute: impl FnOnce(R) -> Result<ScheduledShardOutcome>,
) -> Result<ScheduledShardOutcome> {
    let mut guard =
        aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOriginAbortGuard::new(origins);
    let mut marker_guard =
        aiperf_workloads::scheduling::marker_frontier::MarkerFrontierAbortGuard::new(
            marker_frontiers,
        );
    let outcome = execute(initialize()?)?;
    guard.complete();
    marker_guard.complete();
    Ok(outcome)
}

/// Run one shard on a worker-local current-thread runtime and `LocalSet`.
fn run_worker_thread(
    shared: &ShardedShared,
    worker_id: usize,
    coordinator_sidecar_tx: tokio::sync::mpsc::UnboundedSender<
        aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
    >,
    phase_sidecar_presence: &[bool],
) -> Result<ScheduledShardOutcome> {
    run_initialized_worker(
        &shared.fixed_schedule_origins,
        &shared.marker_frontiers,
        || {
            // IO + time only; see the note in turn_execution::run_worker_thread
            // for why this does not remove tokio's orphan sweep.
            tokio::runtime::Builder::new_current_thread()
                .enable_io()
                .enable_time()
                .build()
                .with_context(|| format!("creating sharded scheduled worker {worker_id} runtime"))
        },
        |runtime| {
            let local = tokio::task::LocalSet::new();
            runtime.block_on(local.run_until(execute_scheduled_shard(
                shared,
                worker_id,
                Some(coordinator_sidecar_tx),
                phase_sidecar_presence,
            )))
        },
    )
}

/// Actual successful/incomplete output receipts retained with an execution error.
#[derive(Debug)]
struct ScheduledOutputCleanup {
    observed_end_ns: Option<i64>,
    primary: String,
    admitted: usize,
    // Returned-valid outcomes include both successful and failed workers.
    returned: usize,
    successful: usize,
    failed: usize,
    excess: usize,
    secondary: Vec<anyhow::Error>,
    receipts: Vec<crate::kernel::output_worker::OutputReceipt>,
    failures: Vec<crate::kernel::output_worker::OutputDrainError>,
}

impl std::fmt::Display for ScheduledOutputCleanup {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{}; scheduled output cleanup reconciled {} receipt(s), {}/{} admitted handoffs ({} successful, {} failed), {} excess handoff(s)",
            self.primary,
            self.receipts.len(),
            self.returned,
            self.admitted,
            self.successful,
            self.failed,
            self.excess,
        )?;
        for error in &self.secondary {
            write!(formatter, "; scheduled secondary failure: {error:#}")?;
        }
        for failure in &self.failures {
            write!(formatter, "; selected drain failed: {failure}")?;
        }
        Ok(())
    }
}

/// Preserve encounter order, except that the first typed self-abort becomes primary.
/// A displaced primary is inserted before earlier secondaries to retain their order.
fn retain_scheduled_failure(
    primary: &mut Option<anyhow::Error>,
    secondary: &mut Vec<anyhow::Error>,
    result: Result<()>,
) {
    if let Err(error) = result {
        let is_abort = error
            .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
            .is_some();
        match primary.take() {
            None => *primary = Some(error),
            Some(current)
                if is_abort
                    && current
                        .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
                        .is_none() =>
            {
                *primary = Some(error);
                secondary.insert(0, current);
            }
            Some(current) => {
                *primary = Some(current);
                secondary.push(error);
            }
        }
    }
}

/// Match only the bridge's duplicate report of an already-failed worker result.
fn is_duplicate_coordinator_worker_retirement(error: &anyhow::Error) -> bool {
    let mut chain = error.chain();
    let (Some(_), Some(cause), None) = (chain.next(), chain.next(), chain.next()) else {
        return false;
    };
    cause.downcast_ref::<WorkerRetirementFailure>().is_some()
}

/// Render genuine secondary causes without repeating a worker's own failure
/// through the coordinator bridge, including when cleanup failures are bundled.
fn render_scheduled_secondary(error: &anyhow::Error) -> String {
    let shutdown = error.downcast_ref::<crate::kernel::shutdown::ShutdownFailures>();
    let skip_outer_shutdown = shutdown.is_some_and(|shutdown| {
        error
            .chain()
            .next()
            .is_some_and(|cause| cause.to_string() == shutdown.to_string())
    });
    if shutdown.is_some() && !skip_outer_shutdown {
        return format!("{error:#}");
    }
    let mut parts = Vec::new();
    if let Some(shutdown) = shutdown {
        for failure in shutdown.failures.iter().rev() {
            if failure
                .error
                .downcast_ref::<WorkerRetirementFailure>()
                .is_some()
            {
                continue;
            }
            parts.push(format!(
                "{} also failed during shutdown: {:#}",
                failure.stage, failure.error
            ));
        }
    }
    for (index, cause) in error.chain().enumerate() {
        // Skip the shutdown wrapper only when it is actually outermost.
        if (index == 0 && skip_outer_shutdown)
            || cause.downcast_ref::<WorkerRetirementFailure>().is_some()
        {
            continue;
        }
        parts.push(cause.to_string());
    }
    parts.join(": ")
}

/// Take the complete closed-owner census before any fallible metric merge.
/// Failure cleanup never publishes selected outputs and reconciles every reachable
/// owner before returning the primary failure with secondary errors retained.
async fn merge_shards(
    mut shards: Vec<Option<Result<ScheduledShardOutcome>>>,
    shutdown: Result<()>,
    admitted: usize,
    startup_error: Option<anyhow::Error>,
    observed_end_ns: Option<i64>,
    abort: Option<anyhow::Error>,
) -> Result<ScheduledShardOutcome> {
    let returned = shards
        .iter()
        .take(admitted)
        .filter(|shard| shard.is_some())
        .count();
    let successful = shards
        .iter()
        .take(admitted)
        .filter(|shard| matches!(shard, Some(Ok(_))))
        .count();
    let failed = returned - successful;
    let excess = shards.len().saturating_sub(admitted);
    let mut pending = Vec::new();
    let mut receipts = Vec::new();
    for shard in &mut shards {
        if let Some(Ok(shard)) = shard {
            pending.append(&mut shard.selected_outputs);
            receipts.append(&mut shard.native_output_receipts);
        }
    }
    // Start with a launch/start failure; a later typed abort may become primary
    // while this error is retained with its own context as secondary.
    let mut primary = startup_error;
    let mut secondary = Vec::new();
    if shards.is_empty() {
        retain_scheduled_failure(
            &mut primary,
            &mut secondary,
            Err(anyhow!("sharded scheduled run produced no shards to merge")),
        );
    }
    let mut combined: Option<ScheduledShardOutcome> = None;
    for (worker_id, shard) in shards.into_iter().enumerate() {
        let result = match shard {
            Some(Ok(shard)) => match &mut combined {
                Some(combined) => combined.absorb(shard),
                None => {
                    combined = Some(shard);
                    Ok(())
                }
            },
            Some(Err(error)) => Err(error),
            None => Err(anyhow!(
                "sharded scheduled worker {worker_id} produced no shard"
            )),
        };
        retain_scheduled_failure(&mut primary, &mut secondary, result);
    }
    retain_scheduled_failure(&mut primary, &mut secondary, shutdown);
    if let Some(abort) = abort {
        retain_scheduled_failure(&mut primary, &mut secondary, Err(abort));
    }
    if let Some(mut error) = primary {
        if error
            .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
            .is_some()
            && let Some(failure) =
                error.downcast_mut::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        {
            for secondary in &secondary {
                if is_duplicate_coordinator_worker_retirement(secondary) {
                    continue;
                }
                if let Some(abort) = secondary
                    .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>(
                ) {
                    let message = secondary
                        .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
                        .map_or(&abort.reason_detail, |secondary_failure| {
                            &secondary_failure.message
                        });
                    failure
                        .message
                        .push_str(&format!("; additional self-abort: {message}"));
                } else {
                    failure.message.push_str(&format!(
                        "; scheduled run also failed: {}",
                        render_scheduled_secondary(secondary)
                    ));
                }
            }
        }
        let mut failures = Vec::new();
        // Keep every successful stopped capability alive until the entire
        // census drains. Discarding one early would revoke later owners before
        // their actual successful or incomplete receipts could be collected.
        let mut drained = Vec::with_capacity(pending.len());
        for pending in pending {
            match pending.drain().await {
                Ok(output) => {
                    receipts.push(output.receipt.clone());
                    drained.push(output);
                }
                Err(error) => {
                    if let Some(receipt) = &error.receipt {
                        receipts.push(receipt.clone());
                    }
                    failures.push(*error);
                }
            }
        }
        drop(drained);
        let cleanup = ScheduledOutputCleanup {
            observed_end_ns,
            primary: error.to_string(),
            admitted,
            returned,
            successful,
            failed,
            excess,
            secondary,
            receipts,
            failures,
        };
        return Err(error.context(cleanup));
    }
    let mut combined = combined.context("sharded scheduled run produced no successful shards")?;
    combined.selected_outputs = pending;
    combined.native_output_receipts = receipts;
    // Dense global ordinals make retained row order independent of thread
    // completion. Folded shards retain only grouped errors.
    if let crate::capture::execute::capture_service::processors::ShardRecords::Retained(records) =
        &mut combined.records
    {
        records.sort_by_key(|record| record.ingest.request_index);
    }
    Ok(combined)
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
#[path = "sharded_scheduled/output_cleanup_tests.rs"]
mod output_cleanup_tests;

#[cfg(test)]
mod tests;
