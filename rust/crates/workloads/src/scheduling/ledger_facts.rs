// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The private disposition ledger's fact vocabulary and the sink the scheduling
//! runtime reports it through.
//!
//! The runtime decides which facts exist at its native lifecycle decisions; the
//! engine's capture ledger owns the writer thread that serializes them. A sink
//! never blocks and never changes the run: `false` from [`LedgerSink::observe`]
//! is a proof-delivery failure, not a benchmark or transport error.

use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use serde::Serialize;
use uuid::Uuid;

/// Where a scheduled runtime reports its private-ledger facts.
///
/// Implemented by the engine's ledger producer; a runtime holds at most one,
/// attached before issuance.
pub trait LedgerSink {
    /// Try to retain one fact without waiting or changing the run.
    fn observe(&self, fact: LedgerFact) -> bool;
}

/// Initiator of a cancellation intent, never inferred from a terminal error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CancellationScope {
    /// Run-wide teardown cancelled every phase.
    Run,
    /// The phase's own grace escalation cancelled in-flight work.
    Phase,
    /// The agentic replay driver cancelled after an actual fatal phase error.
    PhaseFailure,
    /// The scheduler cancelled after a fatal execution delivery failure,
    /// including the credit report stream ending with credits outstanding.
    ExecutionDeliveryFailure,
}

/// The runtime's actual record-retention decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordDisposition {
    /// Record processing receives this terminal, including workload cancellation.
    Recorded,
    /// The existing phase/local policy excludes this terminal from records.
    Discarded,
}

/// The local code path that settled a credit.
///
/// Local settlement evidence only: never a worker acknowledgement, a physical
/// abort or disconnect, or a sent/unsent fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DispositionOrigin {
    /// An ordinary awaited dispatch future returned.
    AwaitedDispatch,
    /// An awaited dispatch task was dropped before its final recording decision,
    /// including while its completion callback was suspended.
    DroppedAwaitedDispatch,
    /// Credit placement observed an already-cancelled credit before routing.
    PreCancelledPlacement,
    /// The credit transport refused the credit; no worker held it.
    RouteFailure,
    /// A worker returned the credit with a terminal result.
    ReturnedCredit,
    /// Local worker-loss recovery synthesized the return.
    SyntheticRecovery,
    /// A worker reported cancellation without a terminal result.
    CancelledReturn,
    /// The scheduler settled locally after a fatal execution delivery failure,
    /// including a credit stranded by the end of the credit report stream.
    ExecutionDeliveryFailure,
    /// A queued credit settlement task was dropped before its final recording
    /// decision, including while its completion callback was suspended.
    DroppedCreditSettlement,
}

/// Body-free facts supplied at existing native lifecycle decisions.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LedgerFact {
    /// A scheduled phase runtime enrolled before issuing anything.
    PhaseAttached {
        /// Execution-order phase index used by every later row.
        phase_index: usize,
        /// Authored phase identifier.
        phase_id: String,
        /// `warmup` or `profiling`.
        phase_kind: &'static str,
    },
    /// Issuance accounting accepted this exact credit before placement.
    Accepted {
        /// Owning phase index.
        phase_index: usize,
        /// Native credit identifier, not a fabricated request ordinal.
        credit_id: u64,
        /// Native measurement UUID.
        uuid: Uuid,
        /// The issuer's existing clock observation; no extra clock read.
        issued_clock_ns: i64,
        /// The issuer origin in the same injected clock namespace.
        issuer_origin_clock_ns: i64,
    },
    /// An actual initiator latched cancellation for this phase.
    CancellationIntent {
        /// Owning phase index.
        phase_index: usize,
        /// Explicit initiating scope.
        scope: CancellationScope,
    },
    /// Final record policy, observed before destructive capture cleanup.
    Disposition {
        /// Owning phase index.
        phase_index: usize,
        /// Native measurement UUID.
        uuid: Uuid,
        /// Actual record-retention policy.
        disposition: RecordDisposition,
        /// Actual local settlement path.
        origin: DispositionOrigin,
        /// Genuine terminal status, absent when no terminal outcome exists.
        terminal: Option<ReplayTerminalStatus>,
    },
}
