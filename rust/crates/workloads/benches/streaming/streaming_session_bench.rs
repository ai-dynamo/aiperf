// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-session cost of driving the native conversation streaming program.
//!
//! One sample is exactly one complete streamed session set: every authored turn
//! is ingested in stream order, every emitted request action is settled with its
//! terminal execution event, and the run closes with one format watermark. No
//! stage is measured in isolation, so work merely moved between ingest, drain,
//! and frontier publication cannot register as a saving here.
//!
//! Primary instruments: allocation count and allocated bytes from the shared
//! counting global allocator, taken over the whole operation, plus wall-clock.
//! The allocation figures are deterministic integers, so a before/after
//! comparison of two measured runs is airtight. Their receipt prints the raw
//! totals, the pass count, and the provenance of the counts: the instrument
//! that observed them, whether `AIPERF_BENCH_DISABLE_ALLOC_PROBE` suppressed the
//! probe, and whether the figures are measured at all. A run with the probe
//! suppressed, or a target that installs no counting allocator (Windows), prints
//! `null` for every allocation figure — "not measured" must never read as
//! "measured zero". Its per-action/per-cycle readings divide by the units in
//! every measured pass. Elapsed and allocation receipts are taken in separate
//! passes over the same deterministic workload, because the allocation probe's
//! own contract forbids an open counting interval while elapsed time is
//! measured. Wall-clock is reported as the **median** of the
//! per-iteration samples, which is what a speed claim must be read from:
//! allocations are a proxy for allocator pressure, not for elapsed time.
//!
//! `checksum` folds every emitted action identity and every published causal
//! frontier digest, so an optimization that changes emitted bytes or event
//! ordering fails the run instead of silently "winning".
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench streaming_streaming_session_bench
//! ```
//!
//! Prints exactly one JSON line per case; a live-session count repeated in
//! `AIPERF_FRONTIER_BENCH_SESSIONS` prints its case name once per occurrence.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// The counting allocator this executable installs, or
/// [`measurement::NO_ALLOCATION_INSTRUMENT`].
///
/// The `#[global_allocator]` comes from the support module above, which is
/// attached only on non-Windows targets. Windows installs no counting
/// allocator, so every allocation figure taken there is not measured.
const ALLOCATION_INSTRUMENT: &str = if cfg!(windows) {
    measurement::NO_ALLOCATION_INSTRUMENT
} else {
    "aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator"
};

use std::cell::RefCell;
use std::hint::black_box;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::ProgramBuilder;
use aiperf_workloads::streaming::action::{
    ActionEventIdentity, ActionExecutionEvent, ActionTerminalDisposition, ActionTerminalReceipt,
};
use aiperf_workloads::streaming::budget::{BudgetLimits, StreamingResourceBudget};
use aiperf_workloads::streaming::format::SessionWatermark;
use aiperf_workloads::streaming::identity::{
    ActionAttemptId, ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId,
    SessionOwnershipEpoch, StableActionId, StableOrderKey, stable_record_id_from_key,
    stable_session_key,
};
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use aiperf_workloads::streaming::reliability::{
    OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
    StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
};
use aiperf_workloads::streaming::session::conversation::{
    ConversationProgramConfig, StreamingConversationCoordinator,
};
use aiperf_workloads::streaming::session::{
    DatasetActionSink, SessionCoordinatorError, SessionQuarantineClosureProof,
    StreamingSessionCoordinator, StreamingSessionPrepareContext,
};
use aiperf_workloads::streaming::unit::{
    ConversationTurnFragment, EventTimeUtc, ExecutableDatasetAction, SessionFragmentLease,
    SessionMutationV1, SourcePosition, StreamingSessionFragment, UnitProvenance,
};
use async_trait::async_trait;

/// Conversations driven concurrently in one sample.
const SESSIONS: usize = 64;
/// Authored turns per conversation.
const TURNS: usize = 16;
/// Authored content bytes per turn.
const TURN_BYTES: usize = 256;
/// Measured samples per case. Odd, so the median is a real sample.
const ITERATIONS: usize = 31;
/// Discarded samples before measuring.
const WARMUP: usize = 3;

const NAMESPACE: &[u8] = b"aiperf.bench.streaming.session";
const PROGRAM_DIGEST: ContentDigest = ContentDigest::from_bytes([0x11; 32]);
const RUN_ID: ContentDigest = ContentDigest::from_bytes([0x22; 32]);
const STREAM_DIGEST: ContentDigest = ContentDigest::from_bytes([0x33; 32]);
const SOURCE_IDENTITY: ImmutableObjectIdentity = ImmutableObjectIdentity::from_bytes([0x44; 32]);
const PARTITION: ImmutableObjectIdentity = ImmutableObjectIdentity::from_bytes([0x55; 32]);
const FORMAT_DIGEST: ContentDigest = ContentDigest::from_bytes([0x66; 32]);
const TIE_BREAK: StableOrderKey = StableOrderKey::from_bytes([0x77; 32]);

#[path = "support/frontier_options.rs"]
mod frontier_options;

#[path = "support/measurement.rs"]
mod measurement;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    // Parse the complete opt-in list before constructing or measuring any case.
    let extra_counts = extra_session_counts();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    // Built once, outside every measured region: the conversation program never
    // touches the tokenizer, so charging its construction to the operation
    // would inflate the receipt with harness cost.
    let tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer> =
        Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());

    // The wide case is the concurrent replay: many live conversations, so the
    // per-event cost that scales with live state is exercised. The narrow case
    // is one conversation, where that scaling term is absent; comparing the two
    // separates a fixed per-action cost from one that grows with retained state.
    measure(
        &runtime,
        &tokenizer,
        "conversation_session_wide",
        SESSIONS,
        TURNS,
    );
    measure(
        &runtime,
        &tokenizer,
        "conversation_session_narrow",
        1,
        TURNS,
    );
    // Extra live-session counts, so the scaling law in live sessions is visible
    // within one binary. `AIPERF_FRONTIER_BENCH_SESSIONS=256` adds a case at 256
    // live conversations plus a matching churn case. Without the variable,
    // only the two original default cases are measured and printed.
    for sessions in extra_counts {
        measure(
            &runtime,
            &tokenizer,
            "conversation_session_scale",
            sessions,
            TURNS,
        );
        // Churn is opt-in with the same live width as the scale case.
        measure_churn(
            &runtime,
            &tokenizer,
            "conversation_admission_churn",
            sessions,
            256,
        );
    }
}

/// Additional live-session counts from `AIPERF_FRONTIER_BENCH_SESSIONS`.
fn extra_session_counts() -> Vec<usize> {
    let raw = match std::env::var("AIPERF_FRONTIER_BENCH_SESSIONS") {
        Ok(raw) => Some(raw),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => panic!("invalid AIPERF_FRONTIER_BENCH_SESSIONS: {error}"),
    };
    frontier_options::session_counts(raw.as_deref())
        .expect("validate every session count before any measurement")
}

fn measure(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    case: &str,
    sessions: usize,
    turns: usize,
) {
    let mut expected = None;
    for pass in 0..WARMUP {
        let (checksum, actions) = drive(runtime, tokenizer, sessions, turns);
        assert_eq!(actions, sessions * turns, "warmup pass {pass} action count");
        match expected {
            None => expected = Some(checksum),
            Some(previous) => assert_eq!(checksum, previous, "warmup pass {pass} drifted"),
        }
    }
    let expected = expected.expect("at least one warmup pass");

    let actions = sessions * turns;
    let (elapsed_ns, totals) =
        measurement::measure_passes(ITERATIONS, expected, actions, |_pass| {
            drive(runtime, tokenizer, sessions, turns)
        });
    let receipt = measurement::CaseReceipt {
        iterations: ITERATIONS,
        units_per_pass: actions,
        allocation: allocation_provenance(&totals),
        allocation_count: totals.allocation_count,
        allocated_bytes: totals.allocated_bytes,
        elapsed_ns,
    };
    // Median, not mean: a single scheduling hiccup on a shared cluster moves the
    // mean and leaves the median alone, and the median is what an interleaved
    // before/after comparison is read from.
    let elapsed = receipt.elapsed();
    let iterations = receipt.iterations;
    let allocation = receipt.allocation;
    let allocation_count = allocation.figure(receipt.allocation_count);
    let allocated_bytes = allocation.figure(receipt.allocated_bytes);
    let allocs_per_action = allocation.figure(format_args!("{:.3}", receipt.allocs_per_unit()));
    let bytes_per_action = allocation.figure(format_args!("{:.1}", receipt.bytes_per_unit()));
    let median_ns = elapsed.median_ns;
    let mean_ns = elapsed.mean_ns;
    let ns_per_action = median_ns as f64 / actions as f64;
    println!(
        "{{\"case\":\"{case}\",\"sessions\":{sessions},\"turns\":{turns},\
         \"iterations\":{iterations},\"actions\":{actions},\
         \"allocation_instrument\":\"{}\",\"allocation_probe_suppressed\":{},\
         \"allocation_measured\":{},\"allocation_count\":{allocation_count},\
         \"allocated_bytes\":{allocated_bytes},\"allocs_per_action\":{allocs_per_action},\
         \"bytes_per_action\":{bytes_per_action},\"median_ns\":{median_ns},\"mean_ns\":{mean_ns},\
         \"ns_per_action\":{ns_per_action:.1},\"checksum\":{expected}}}",
        allocation.instrument,
        allocation.suppressed_by_environment,
        allocation.is_measured(),
    );
    black_box(receipt.allocation_count);
    black_box(receipt.allocated_bytes);
    black_box(median_ns);
}

/// Measure one admission/churn case: admit a session, settle it, retire it.
///
/// Hold `sessions - 1` resident sessions while each cycle admits and retires
/// one more, exercising rebuilds at the requested width. Setup is included in
/// allocation/time totals; the output labels resident and peak counts. Both
/// receipts cover the identical cycle set, taken in separate passes. Elapsed
/// remains a hypothesis until an interleaved before/after comparison exists.
///
/// The per-cycle figures divide the whole receipt by `cycles`, so they also
/// carry the `sessions - 1` resident admissions, amortized over the cycle
/// count: at `sessions = 256` one cycle's worth of setup is inside every
/// per-cycle reading. `resident_sessions` names those setup admissions, so a
/// reader can separate the marginal admit-retire cost from the setup amortized
/// into it.
fn measure_churn(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    case: &str,
    sessions: usize,
    cycles: usize,
) {
    let expected_actions = cycles + sessions - 1;
    let mut expected = None;
    for pass in 0..WARMUP {
        let (checksum, actions) = drive_churn(runtime, tokenizer, sessions, cycles);
        assert_eq!(actions, expected_actions, "warmup pass {pass} action count");
        match expected {
            None => expected = Some(checksum),
            Some(previous) => assert_eq!(checksum, previous, "warmup pass {pass} drifted"),
        }
    }
    let expected = expected.expect("at least one warmup pass");

    let (elapsed_ns, totals) =
        measurement::measure_passes(ITERATIONS, expected, expected_actions, |_pass| {
            drive_churn(runtime, tokenizer, sessions, cycles)
        });
    let receipt = measurement::CaseReceipt {
        iterations: ITERATIONS,
        units_per_pass: cycles,
        allocation: allocation_provenance(&totals),
        allocation_count: totals.allocation_count,
        allocated_bytes: totals.allocated_bytes,
        elapsed_ns,
    };
    let elapsed = receipt.elapsed();
    let iterations = receipt.iterations;
    let allocation = receipt.allocation;
    let allocation_count = allocation.figure(receipt.allocation_count);
    let allocated_bytes = allocation.figure(receipt.allocated_bytes);
    let allocs_per_cycle = allocation.figure(format_args!("{:.3}", receipt.allocs_per_unit()));
    let bytes_per_cycle = allocation.figure(format_args!("{:.1}", receipt.bytes_per_unit()));
    let median_ns = elapsed.median_ns;
    let ns_per_cycle = median_ns as f64 / cycles as f64;
    let residents = sessions - 1;
    println!(
        "{{\"case\":\"{case}\",\"sessions\":{sessions},\"resident_sessions\":{residents},\"actions\":{expected_actions},\"cycles\":{cycles},\"iterations\":{iterations},\
         \"allocation_instrument\":\"{}\",\"allocation_probe_suppressed\":{},\
         \"allocation_measured\":{},\"allocation_count\":{allocation_count},\
         \"allocated_bytes\":{allocated_bytes},\
         \"allocs_per_cycle\":{allocs_per_cycle},\"bytes_per_cycle\":{bytes_per_cycle},\
         \"median_ns\":{median_ns},\"ns_per_cycle\":{ns_per_cycle:.1},\"checksum\":{expected}}}",
        allocation.instrument,
        allocation.suppressed_by_environment,
        allocation.is_measured(),
    );
    black_box(receipt.allocation_count);
    black_box(receipt.allocated_bytes);
    black_box(median_ns);
}

/// Provenance of the allocation figures printed for one case.
///
/// The instrument is fixed per executable; whether the probe was suppressed is
/// recorded by [`measurement::measure_passes`] while it runs the passes, so this
/// only joins the two.
fn allocation_provenance(
    totals: &measurement::AllocationTotals,
) -> measurement::AllocationProvenance {
    measurement::AllocationProvenance {
        instrument: ALLOCATION_INSTRUMENT,
        suppressed_by_environment: totals.probe_suppressed,
    }
}

/// Drive one admission/churn cycle set, returning `(checksum, actions)`.
fn drive_churn(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    sessions: usize,
    cycles: usize,
) -> (u64, usize) {
    runtime.block_on(async {
        let state_budget = budget(sessions + cycles * 2 + 64, 1 << 26);
        let fragment_budget = budget(sessions + cycles * 2 + 64, 1 << 26);
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: PROGRAM_DIGEST,
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes(*RUN_ID.as_bytes())),
            stream_semantic_digest: STREAM_DIGEST,
            source_identity: SOURCE_IDENTITY,
            session_state_budget: state_budget,
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: Rc::clone(&builder),
            programs: Rc::clone(&programs),
            tokenizer: Arc::clone(tokenizer),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut config = ConversationProgramConfig {
            max_active_sessions: sessions,
            max_turns_per_session: 2,
            max_transcript_bytes: 1 << 24,
            max_pending_mutations_per_session: 8,
            max_quarantine_tombstones: cycles + 1,
            ..ConversationProgramConfig::default()
        };
        config.closure.honors_hard_watermark = false;
        let mut coordinator = StreamingConversationCoordinator::new(
            config,
            &context,
            Rc::clone(&builder),
            Rc::clone(&programs),
        );
        let mut sink = FoldSink::default();

        let residents = sessions - 1;
        for resident in 0..residents {
            let event_time = EventTimeUtc::new((resident as i64 + 1) * 1_000_000).unwrap();
            coordinator
                .ingest(
                    turn_fragment(&fragment_budget, resident, 0, event_time),
                    &mut sink,
                )
                .await
                .expect("admit retained resident");
            for action_id in sink.take_actions() {
                coordinator
                    .observe_execution(terminal_event(action_id), &mut sink)
                    .await
                    .expect("settle resident action");
            }
        }
        assert_eq!(coordinator.active_session_count(), residents);
        for cycle in 0..cycles {
            let session = residents + cycle;
            let event_time = EventTimeUtc::new((session as i64 + 1) * 1_000_000)
                .expect("non-negative event time");
            coordinator
                .ingest(
                    turn_fragment(&fragment_budget, session, 0, event_time),
                    &mut sink,
                )
                .await
                .expect("ingest admits the churn session");
            for action_id in sink.take_actions() {
                coordinator
                    .observe_execution(terminal_event(action_id), &mut sink)
                    .await
                    .expect("terminal settles the emitted action");
            }
            assert_eq!(
                coordinator.active_session_count(),
                sessions,
                "peak live width"
            );
            coordinator
                .quarantine_session(
                    stable_session_key(NAMESPACE, format!("session-{session:04}").as_bytes()),
                    ContentDigest::from_bytes([0x99; 32]),
                    SessionQuarantineClosureProof::AuthoredClose,
                )
                .expect("the churn session retires");
            coordinator
                .advance_watermark(
                    SessionWatermark {
                        through: event_time,
                        digest: FORMAT_DIGEST,
                    },
                    &mut sink,
                )
                .await
                .expect("watermark advances");
            assert_eq!(
                coordinator.active_session_count(),
                residents,
                "resident live width"
            );
        }

        (sink.checksum, sink.actions)
    })
}

/// Drive one complete streamed session set, returning `(checksum, actions)`.
fn drive(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    sessions: usize,
    turns: usize,
) -> (u64, usize) {
    runtime.block_on(async {
        let state_budget = budget(sessions * turns + 64, 1 << 26);
        let fragment_budget = budget(sessions * turns + 64, 1 << 26);
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(ProgramBuilder::default()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: PROGRAM_DIGEST,
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes(*RUN_ID.as_bytes())),
            stream_semantic_digest: STREAM_DIGEST,
            source_identity: SOURCE_IDENTITY,
            session_state_budget: state_budget,
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: Rc::clone(&builder),
            programs: Rc::clone(&programs),
            tokenizer: Arc::clone(tokenizer),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let config = ConversationProgramConfig {
            max_active_sessions: sessions,
            max_turns_per_session: turns as u64 + 1,
            max_transcript_bytes: 1 << 24,
            max_pending_mutations_per_session: 8,
            max_quarantine_tombstones: 1,
            ..ConversationProgramConfig::default()
        };
        let mut coordinator = StreamingConversationCoordinator::new(
            config,
            &context,
            Rc::clone(&builder),
            Rc::clone(&programs),
        );
        let mut sink = FoldSink::default();

        // Stream order: one authored turn per conversation per round, each
        // settled by its terminal execution event before the next round.
        for turn in 0..turns {
            for session in 0..sessions {
                let fragment = turn_fragment(
                    &fragment_budget,
                    session,
                    turn,
                    EventTimeUtc::new((turn as i64 + 1) * 1_000_000)
                        .expect("non-negative event time"),
                );
                coordinator
                    .ingest(fragment, &mut sink)
                    .await
                    .expect("ingest accepts the authored turn");
                for action_id in sink.take_actions() {
                    coordinator
                        .observe_execution(terminal_event(action_id), &mut sink)
                        .await
                        .expect("terminal settles the emitted action");
                }
            }
            coordinator
                .advance_watermark(
                    SessionWatermark {
                        through: EventTimeUtc::new((turn as i64 + 1) * 1_000_000)
                            .expect("non-negative watermark"),
                        digest: FORMAT_DIGEST,
                    },
                    &mut sink,
                )
                .await
                .expect("watermark advances");
        }

        (sink.checksum, sink.actions)
    })
}

fn budget(items: usize, bytes: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items: items,
        max_bytes: bytes,
    })
    .expect("valid bench budget")
}

fn turn_fragment(
    fragment_budget: &StreamingResourceBudget,
    session: usize,
    turn: usize,
    event_time: EventTimeUtc,
) -> StreamingSessionFragment {
    let content = vec![b'x'; TURN_BYTES];
    let lease = SessionFragmentLease::try_from(
        fragment_budget
            .try_acquire(1, content.len())
            .expect("fragment charge fits the bench budget"),
    )
    .expect("one-item fragment lease");
    let ordinal = turn as u64;
    StreamingSessionFragment {
        record_id: stable_record_id_from_key(
            NAMESPACE,
            format!("session-{session:04}-turn-{turn:04}").as_bytes(),
        ),
        session_key: stable_session_key(NAMESPACE, format!("session-{session:04}").as_bytes()),
        source_position: SourcePosition::new(ordinal),
        source_partition: PARTITION,
        event_time: Some(event_time),
        stable_tie_break: TIE_BREAK,
        predecessors: Default::default(),
        mutation: SessionMutationV1::ConversationTurn(ConversationTurnFragment {
            role: "user".to_owned(),
            content,
            turn_ordinal: ordinal,
            request_token_limits: None,
        }),
        provenance: UnitProvenance {
            source_partition: PARTITION,
            source_position: SourcePosition::new(ordinal),
            format_semantic_digest: FORMAT_DIGEST,
        },
        lease,
    }
}

fn terminal_event(action_id: StableActionId) -> ActionExecutionEvent {
    ActionExecutionEvent::Terminal(ActionTerminalReceipt {
        event: ActionEventIdentity {
            action_id,
            attempt_id: ActionAttemptId::from_bytes([0x88; 32]),
            ownership_epoch: SessionOwnershipEpoch::new(0),
            event_ordinal: 0,
        },
        disposition: ActionTerminalDisposition::Completed,
    })
}

/// Sink that folds emitted identity into a checksum without retaining payloads.
///
/// Retaining actions would make the harness itself the measured cost, so this
/// keeps only the ids the driver must settle and a running fold.
#[derive(Default)]
struct FoldSink {
    pending: Vec<StableActionId>,
    actions: usize,
    checksum: u64,
}

impl FoldSink {
    fn take_actions(&mut self) -> Vec<StableActionId> {
        std::mem::take(&mut self.pending)
    }

    fn fold(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.checksum = self
                .checksum
                .rotate_left(5)
                .wrapping_mul(0x0100_0000_01b3)
                .wrapping_add(u64::from(*byte));
        }
    }
}

#[async_trait(?Send)]
impl DatasetActionSink for FoldSink {
    async fn send_action(
        &mut self,
        action: ExecutableDatasetAction,
    ) -> Result<(), SessionCoordinatorError> {
        self.actions += 1;
        self.fold(action.action_id().as_bytes());
        self.pending.push(action.action_id());
        Ok(())
    }

    async fn advance_causal_frontier(
        &mut self,
        frontier: aiperf_workloads::streaming::identity::SessionCausalFrontier,
    ) -> Result<(), SessionCoordinatorError> {
        self.fold(frontier.digest.as_bytes());
        self.fold(&frontier.through_sequence.get().to_le_bytes());
        Ok(())
    }
}

#[derive(Debug)]
struct SilentReporter;

#[async_trait(?Send)]
impl StreamingIssueReporterEndpoint for SilentReporter {
    async fn report(
        &self,
        _issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        Ok(StreamingIssueReportStatus::Accepted)
    }
}
