// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted-versus-engine decision parity: the compile-checked skeleton of
//! `decision_replay_equal`.
//!
//! It lives here because the composition root (`aiperf`) is the crate
//! that sees both drivers: its `hosted` module owns the hosted driver and the
//! crate depends on `aiperf-engine`, the live engine.
//! It stays ignored until the live engine runs under virtual-time
//! arbitration (timers fire in arming order), which only the hosted reactor
//! implements; until then every driver step below is `todo!`.
//!
//! # What is compared, and why the comparison is not a tautology
//!
//! The test compares two decision logs:
//!
//! - the HOSTED log: the decisions the hosted execution body makes when the
//!   observations reach it through the AISim seam (`aiperf_workloads::hosted::Observation`
//!   converted from the trace, delivered by `HostedWorkload::step`), and its
//!   issued requests leave as `StepOutput::submits` and `StepOutput::cancels`;
//! - the ENGINE log: the decisions the live engine makes when the same
//!   observations reach it as transport responses (a recorded
//!   `RequestExecutorFactory` handed to
//!   `aiperf_engine::runtime::execute::entrypoints::execute_prepared_native_plan_uncommitted_selected`),
//!   and its issued requests leave through the dispatch projection
//!   (`project_request`) to that transport.
//!
//! This test does not compare lowering. The two logs come out of two
//! disjoint paths between the trace and the decision projection, and they can
//! diverge wherever those paths differ:
//!
//! - observation ingestion: seam conversion and the hosted reactor's step
//!   refusals, versus transport-stamped responses settled by the engine;
//! - identity minting: the hosted coordinate mint versus the engine's own
//!   minting sites (about 30 `Uuid::new_v4` calls the plan must parameterise);
//! - issue order and placement: the hosted scheduler versus the engine's
//!   centralized credit issuer, router and worker lanes;
//! - cancellation: the hosted timers versus the engine's request deadline and
//!   cancel path, including the documented tie physics (a hosted tie ends
//!   Canceled; a live delivered terminal is retained);
//! - recorded timing: the hosted `recorded_*_ns: None` divergence versus the
//!   engine's `dry_run` timing taken from graph node metadata.
//!
//! If a refactor ever routes both drivers through one ingestion and issue
//! path, this test degenerates into a tautology too; the driver functions
//! below must keep entering through the two named entry points.
//!
//! The observation source is owned by NEITHER driver: a hand-authored or
//! oracle-captured trace under the replay v1 parity fixtures, never
//! one captured from either driver (a self-captured golden such as
//! `tied_cancel.json` is not a baseline).
//!
//! # Negative control
//!
//! The engine is driven a second time from the same context with one
//! completion withheld. A request whose completion never arrives must end by a
//! deadline cancel, so the engine's log MUST then differ from the hosted log.
//! If it does not, the comparison cannot see observations at all (for example
//! a driver that replays timing it recorded itself), and the positive equality
//! proves nothing.

use aiperf_core::clock::LogicalInstant;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::replay::{
    IdentityPolicy, ObservationClass, ReplayContext, ReplayTrace, RequestId, TerminalStatus,
};

/// The hosted driver's entry, named so this skeleton stops compiling if it moves.
const _HOSTED_ENTRY: for<'a> fn(
    &mut aiperf_workloads::hosted::HostedWorkload,
    aiperf_workloads::hosted::StepInput<'a>,
) -> Result<
    aiperf_workloads::hosted::StepOutput,
    aiperf_workloads::hosted::EmbedError,
> = aiperf_workloads::hosted::HostedWorkload::step;

/// The engine driver's entry, named so this skeleton stops compiling if it moves.
fn _engine_entry() {
    let _ = aiperf_engine::runtime::execute::entrypoints::execute_prepared_native_plan_uncommitted_selected;
}

/// One authored Config v2 document, resolved once for both drivers.
const AUTHORED: &str = "contracts/replay/v1/fixtures/parity/closed-loop-cancel.config.yaml";
/// The observation source owned by neither driver.
const OBSERVATIONS: &str = "contracts/replay/v1/fixtures/parity/closed-loop-cancel.trace.json";

/// The canonical decision projection both drivers are reduced to. Every
/// instant is the instant the workload decided at, never a host step target,
/// and every id is minted under [`IdentityPolicy::CoordinateV1`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct DecisionLog {
    /// Issued requests in issue order, with their decision instants.
    issued: Vec<(LogicalInstant, RequestId)>,
    /// Cancels the workload decided, in (instant, registration) order.
    cancels: Vec<(LogicalInstant, RequestId)>,
    /// Each issued request's single final outcome, in trace order.
    terminals: Vec<(LogicalInstant, RequestId, TerminalStatus)>,
}

/// Which driver executes the run.
#[derive(Clone, Copy, Debug)]
enum Driver {
    /// `aiperf_workloads::hosted::HostedWorkload`, observations through the AISim seam.
    Hosted,
    /// `aiperf_engine::runtime`'s engine, observations through a recorded transport.
    Engine,
}

/// How the host partitions time into steps. Decisions are independent of
/// it, so each driver runs under both.
#[derive(Clone, Copy, Debug)]
enum Partition {
    /// One step to the end of the run.
    Whole,
    /// One step at every instant at which something is pending.
    EveryInstant,
}

/// Resolve the authored document once into the strict run both drivers get.
fn resolve_once(_authored: &str) -> BenchmarkRun {
    todo!("resolve the authored document with the native resolver")
}

/// The replay context of `run`, with the deterministic identity policy injected.
fn replay_context(_run: &BenchmarkRun) -> ReplayContext {
    todo!("derive the context from the resolved run and its prepared input")
}

/// The digest of the portable prepared input `driver` prepared from `authored`.
fn prepared_workload(_driver: Driver, _authored: &str, _run: &BenchmarkRun) -> ArtifactDigest {
    todo!("expose each driver's portable prepared input (source 6) as a digest")
}

/// Load the trace owned by neither driver.
fn observation_source(_path: &str) -> ReplayTrace {
    todo!("author the parity trace under contracts/replay/v1/fixtures/parity/")
}

/// Run `driver` under virtual-time arbitration with an injected virtual
/// clock and spawner, feed it `trace`, and project its decisions.
fn drive(
    _driver: Driver,
    _partition: Partition,
    _run: &BenchmarkRun,
    _context: &ReplayContext,
    _trace: &ReplayTrace,
) -> DecisionLog {
    todo!("both drivers run under virtual-time arbitration with an injected Spawner and clock")
}

/// Withhold the first completed terminal, so that request must end by a cancel.
fn withhold_first_completion(trace: &ReplayTrace) -> ReplayTrace {
    let mut perturbed = trace.clone();
    let first = perturbed
        .observations
        .iter()
        .position(|observation| {
            matches!(
                observation.class,
                ObservationClass::Terminal {
                    status: TerminalStatus::Completed,
                    ..
                }
            )
        })
        .expect("the parity trace completes at least one request");
    perturbed.observations.remove(first);
    perturbed
}

/// The first place two logs differ, or `None` when they are equal.
fn first_divergence(left: &DecisionLog, right: &DecisionLog) -> Option<String> {
    fn first<T: PartialEq + std::fmt::Debug>(
        name: &str,
        left: &[T],
        right: &[T],
    ) -> Option<String> {
        let index = left
            .iter()
            .zip(right)
            .position(|(left, right)| left != right)
            .or((left.len() != right.len()).then(|| left.len().min(right.len())))?;
        Some(format!(
            "{name}[{index}]: {:?} != {:?}",
            left.get(index),
            right.get(index)
        ))
    }
    first("issued", &left.issued, &right.issued)
        .or_else(|| first("cancels", &left.cancels, &right.cancels))
        .or_else(|| first("terminals", &left.terminals, &right.terminals))
}

/// Refuse a log that cannot distinguish anything: it must issue, cancel, and
/// end requests both completed and canceled.
fn assert_non_vacuous(log: &DecisionLog) {
    assert!(log.issued.len() >= 2, "{log:?}");
    assert!(!log.cancels.is_empty(), "{log:?}");
    for status in [TerminalStatus::Completed, TerminalStatus::Canceled] {
        assert!(
            log.terminals.iter().any(|(_, _, ended)| *ended == status),
            "no {status:?} terminal: {log:?}"
        );
    }
}

#[test]
#[ignore = "engine under the hosted virtual-time arbitration is not yet landed: every driver step of this skeleton is todo!(); remove the ignore with the drivers"]
fn decision_replay_equal() {
    // 1. One authored config -> one BenchmarkRun, and both drivers prepared
    //    the same workload from it.
    let run = resolve_once(AUTHORED);
    let context = replay_context(&run);
    assert_eq!(context.identity, IdentityPolicy::CoordinateV1);
    for driver in [Driver::Hosted, Driver::Engine] {
        assert_eq!(
            prepared_workload(driver, AUTHORED, &run),
            context.workload,
            "{driver:?} prepared another workload"
        );
    }

    // 2-3. One replay context, and an observation source owned by neither
    //      driver, recorded under that same context.
    let trace = observation_source(OBSERVATIONS);
    assert_eq!(
        trace.context, context,
        "runs are comparable only under equal contexts"
    );

    // 4-5. Both drivers under the same arbitration, projected to canonical issued
    //      ids, decision instants, cancels and terminals.
    let hosted = drive(Driver::Hosted, Partition::Whole, &run, &context, &trace);
    assert_non_vacuous(&hosted);
    for (driver, partition) in [
        (Driver::Hosted, Partition::EveryInstant),
        (Driver::Engine, Partition::Whole),
        (Driver::Engine, Partition::EveryInstant),
    ] {
        let other = drive(driver, partition, &run, &context, &trace);
        assert_eq!(
            first_divergence(&hosted, &other),
            None,
            "{driver:?} under {partition:?} decided differently"
        );
    }

    // 6. Negative control: it MUST diverge.
    let withheld = withhold_first_completion(&trace);
    let control = drive(Driver::Engine, Partition::Whole, &run, &context, &withheld);
    assert!(
        first_divergence(&hosted, &control).is_some(),
        "withholding a completion from the engine changed none of its decisions, so this \
         comparison cannot see observations"
    );
}
