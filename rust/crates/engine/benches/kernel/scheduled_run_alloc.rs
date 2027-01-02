// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation receipt for complete kernel runs: heap allocations and
//! wall-clock time.
//!
//! One measured iteration is a full `issue -> dispatch -> settle ->
//! record-process -> report` run, so a change is judged on the whole run
//! rather than on a sub-stage. Five scenarios cover the runtime itself and the
//! two dataset workloads:
//!
//! - `production`: `ScheduledRuntime` in the default phase-policy shape --
//!   per-turn timing rows with identities and one terminal record processor.
//! - `no_processor`: the same run with no terminal record processor, isolating
//!   the settle path's processor handoff.
//! - `no_identities`: the same run with `set_timing_record_identities(false)`,
//!   isolating the two per-turn identity copies.
//! - `fixed_schedule`: the fixed-schedule workload end to end, with no prefill
//!   admission pool (the default), so the per-turn prefill-guard cell is the
//!   only admission state.
//! - `request_rate`: the request-rate workload end to end in burst mode, again
//!   with no prefill pool.
//!
//! Two instruments are reported per scenario:
//!
//! - **allocations**: one dedicated armed iteration, counted by a global
//!   allocator. Deterministic, but only a proxy for allocator pressure.
//! - **nanoseconds**: the MEDIAN of `TIMED_ITERATIONS` timed iterations, after
//!   `WARMUP_ITERATIONS` untimed ones. A single shot is not evidence on a
//!   shared host; compare medians of interleaved runs of two binaries.
//!
//! Each scenario prints one JSON line on stderr ending with a content checksum
//! over every settled turn's terminal facts, so a change that alters any
//! settled value changes the checksum.
//!
//! Requires the `test-support` feature for the synthetic dataset source.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-engine --features test-util \
//!     --bench kernel_scheduled_run_alloc
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::{SampledSession, TurnToSend};
use aiperf_core::model::exchange::credit::{
    CreditPhase, IssuedCredit, PreparedEndpointReference, TurnAccounting, TurnDataPolicy,
    TurnEndpoint,
};
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::model::exchange::measure::{
    ModelResponseMetadata, RequestTrace, TurnDispatchOutcome,
};
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::multiturn::AuthoredTurnBackend;
use aiperf_workloads::multiturn::ConversationSource;
use aiperf_workloads::scheduling::fixed_schedule::{
    DatasetFixedScheduleSource, FixedScheduleConfig, FixedScheduleWorkload,
};
use aiperf_workloads::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use aiperf_workloads::scheduling::scheduled::{ScheduledRunReport, TurnDispatcher, Workload};
use aiperf_workloads::scheduling::test_util::timestamped_prepared_source;
use aiperf_workloads::timing::Phase;
use aiperf_workloads::timing::StopConfig;
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;

/// Counts allocation calls and requested bytes while armed.
struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);

fn note_allocation(size: usize) {
    if ARMED.load(Ordering::Relaxed) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_allocation(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn reset_counters() {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
}

fn counters() -> (u64, u64) {
    (
        ALLOCATIONS.load(Ordering::Relaxed),
        ALLOCATED_BYTES.load(Ordering::Relaxed),
    )
}

/// Turns issued and settled inside one measured runtime iteration.
const TURNS: usize = 4_096;
/// Turns per session in the runtime fixture.
const TURNS_PER_SESSION: usize = 4;
/// Turns issued and settled inside one measured workload iteration.
const WORKLOAD_TURNS: usize = 2_048;
/// Untimed whole-run iterations that warm lazy state before timing starts.
const WARMUP_ITERATIONS: usize = 3;
/// Timed whole-run iterations; the reported figure is their median.
const TIMED_ITERATIONS: usize = 15;

/// A dispatcher that answers every turn with the same fixed terminal.
struct FixedDispatcher;

#[async_trait(?Send)]
impl TurnDispatcher for FixedDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        on_first_token(500_000);
        Ok(TurnDispatchOutcome {
            completion_error: CompletionError::Absent,
            start_ns: 1_000_000,
            end_ns: 2_000_000,
            last_content_ns: Some(1_900_000),
            terminal: ReplayTerminalStatus::Completed,
            response_text: format!("reply-{}", turn.turn_index),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: Some(8),
            completion_tokens: Some(3),
            http: RequestTrace::default(),
        })
    }
}

/// A terminal record processor that folds deterministic facts into a digest, so
/// the receipt proves the run produced the same values before and after.
struct DigestProcessor {
    digest: Rc<RefCell<blake3::Hasher>>,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for DigestProcessor {
    async fn process(
        &self,
        credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        let mut digest = self.digest.borrow_mut();
        digest.update(credit.turn_uuid.as_bytes());
        digest.update(&outcome.start_ns.to_le_bytes());
        digest.update(&outcome.end_ns.to_le_bytes());
        digest.update(&outcome.prompt_tokens.unwrap_or(0).to_le_bytes());
        digest.update(&outcome.completion_tokens.unwrap_or(0).to_le_bytes());
        digest.update(outcome.response_text.as_bytes());
        Ok(())
    }
}

/// One deterministic runtime turn for `index`.
fn turn(index: usize) -> TurnToSend {
    let session = format!("session-{}", index / TURNS_PER_SESSION);
    let conversation = format!("conversation-{}", index / TURNS_PER_SESSION);
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: CreditPhase::Profiling,
        uuid: Uuid::from_u128(0x5EED_0000 + index as u128),
        effective_model: None,
        conversation_id: conversation.clone(),
        x_correlation_id: session.clone(),
        request_correlation_id: session.clone(),
        turn_index: index % TURNS_PER_SESSION,
        num_turns: TURNS_PER_SESSION,
        input_length: 16,
        input_tokens: Some(16),
        max_output_tokens: 8,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").expect("static endpoint id"),
        }),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture: ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: SampledSession {
            conversation_id: conversation,
            x_correlation_id: session,
            backend: Rc::new(AuthoredTurnBackend {
                planned_turns: TURNS_PER_SESSION,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

/// A synthetic single-turn-per-conversation source for the workload scenarios.
async fn workload_source(turns: usize) -> Box<dyn ConversationSource> {
    let ids: Vec<String> = (0..turns)
        .map(|index| format!("conversation-{index}"))
        .collect();
    let entries: Vec<(&str, f64)> = ids.iter().map(|id| (id.as_str(), 0.0)).collect();
    timestamped_prepared_source(&entries, "bench-model").await
}

/// Which whole run a scenario measures.
enum ScenarioKind {
    Scheduled { identities: bool, processor: bool },
    FixedSchedule,
    RequestRate,
}

/// One measured scenario.
struct Scenario {
    label: &'static str,
    kind: ScenarioKind,
}

/// What one whole-run iteration produced.
struct RunResult {
    checksum: String,
}

/// Content checksum over every settled turn's terminal facts.
///
/// `include_offsets` also folds in the clock-derived offsets and schedule
/// analysis. That is stable only where the driven clock does not advance
/// between iterations; the workload scenarios schedule turns on the clock, so
/// they hash content only (identity, turn position, terminal) and stay
/// comparable across iterations and binaries.
fn report_checksum(
    report: &ScheduledRunReport,
    digest: Option<&Rc<RefCell<blake3::Hasher>>>,
    include_offsets: bool,
) -> String {
    let mut checksum = blake3::Hasher::new();
    for record in &report.turns {
        if include_offsets {
            // Request identity is stable only for the runtime fixture, whose
            // turns are built with fixed UUIDs; the dataset workloads mint a
            // fresh identity per run.
            checksum.update(record.uuid.as_bytes());
        }
        checksum.update(&(record.turn_index as u64).to_le_bytes());
        checksum.update(&(record.num_turns as u64).to_le_bytes());
        if include_offsets {
            checksum.update(&record.scheduled_offset_ns.to_le_bytes());
            checksum.update(&record.issued_offset_ns.to_le_bytes());
            checksum.update(&record.dispatch_start_offset_ns.unwrap_or(-1).to_le_bytes());
            checksum.update(&record.first_token_offset_ns.unwrap_or(-1).to_le_bytes());
            checksum.update(&record.ttft_ns.unwrap_or(-1).to_le_bytes());
            checksum.update(&record.terminal_offset_ns.unwrap_or(-1).to_le_bytes());
        }
        checksum.update(&[match record.terminal_status {
            Some(ReplayTerminalStatus::Completed) => 0,
            Some(ReplayTerminalStatus::Canceled) => 1,
            Some(ReplayTerminalStatus::Failed) => 2,
            Some(ReplayTerminalStatus::Rejected) => 3,
            None => 4,
        }]);
    }
    checksum.update(&(report.turns.len() as u64).to_le_bytes());
    if include_offsets {
        checksum.update(&(report.schedule_timing.issued_turns as u64).to_le_bytes());
        checksum.update(&(report.schedule_timing.early_turns as u64).to_le_bytes());
        checksum.update(
            &((report.schedule_timing.max_issue_lateness_ms * 1_000_000.0) as i64).to_le_bytes(),
        );
    }
    if let Some(digest) = digest {
        checksum.update(&digest.borrow().finalize().as_bytes()[..8]);
    }
    checksum.finalize().to_hex().to_string()
}

/// Execute one complete run and return its content checksum.
async fn whole_run(scenario: &Scenario, clock: Rc<dyn Clock>) -> RunResult {
    // `start_ns` is this iteration's origin, so offsets stay relative and the
    // checksum is stable across iterations even as the driven clock advances.
    let start_ns = clock.now_ns();
    match &scenario.kind {
        ScenarioKind::Scheduled {
            identities,
            processor,
        } => {
            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                clock,
                start_ns,
                Rc::new(FixedDispatcher),
                StopConfig::default(),
                true,
                Phase::Profiling,
            );
            runtime.set_timing_record_capture(true);
            runtime.set_timing_record_identities(*identities);
            let digest = Rc::new(RefCell::new(blake3::Hasher::new()));
            if *processor {
                runtime.add_record_processor(Rc::new(DigestProcessor {
                    digest: digest.clone(),
                }));
            }
            for index in 0..TURNS {
                let (settled, wait) = tokio::sync::oneshot::channel();
                assert!(runtime.issue_turn(
                    turn(index),
                    0,
                    None,
                    Box::new(move |_, _| {
                        Box::pin(async move {
                            let _ = settled.send(());
                        })
                    }),
                ));
                wait.await.expect("settlement");
            }
            runtime.finalize_terminal_processing().await;
            let report = runtime.finish("bench", None);
            assert_eq!(report.turns.len(), TURNS);
            assert_eq!(report.schedule_timing.issued_turns, TURNS);
            assert_eq!(report.schedule_timing.early_turns, 0);
            RunResult {
                checksum: report_checksum(&report, Some(&digest), true),
            }
        }
        ScenarioKind::FixedSchedule => {
            let source = workload_source(WORKLOAD_TURNS).await;
            let workload = FixedScheduleWorkload::new(
                source,
                Rc::new(
                    DatasetFixedScheduleSource::new(FixedScheduleConfig::default())
                        .expect("fixed-schedule source"),
                ),
                CreditPhase::Profiling,
            )
            .expect("fixed-schedule workload");
            workload.setup().await.expect("fixed-schedule setup");
            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                clock,
                start_ns,
                Rc::new(FixedDispatcher),
                StopConfig::default(),
                true,
                Phase::Profiling,
            );
            workload
                .execute(runtime.clone())
                .await
                .expect("fixed-schedule execute");
            runtime.scheduler().wait_idle().await;
            runtime.finalize_terminal_processing().await;
            let report = runtime.finish("bench", None);
            assert_eq!(report.turns.len(), WORKLOAD_TURNS);
            RunResult {
                checksum: report_checksum(&report, None, false),
            }
        }
        ScenarioKind::RequestRate => {
            let source = workload_source(WORKLOAD_TURNS).await;
            let workload = RequestRateWorkload::new(
                RequestRateConfig {
                    arrival_pattern: ArrivalPattern::ConcurrencyBurst,
                    request_rate: None,
                    arrival_smoothness: None,
                    session_concurrency: None,
                    prefill_concurrency: None,
                    seed: 0,
                },
                source,
            )
            .expect("request-rate workload");
            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                clock,
                start_ns,
                Rc::new(FixedDispatcher),
                StopConfig {
                    total_expected_requests: Some(WORKLOAD_TURNS as u64),
                    ..StopConfig::default()
                },
                true,
                Phase::Profiling,
            );
            workload
                .execute(runtime.clone())
                .await
                .expect("request-rate execute");
            runtime.scheduler().wait_idle().await;
            runtime.finalize_terminal_processing().await;
            let report = runtime.finish("bench", None);
            assert_eq!(report.turns.len(), WORKLOAD_TURNS);
            RunResult {
                checksum: report_checksum(&report, None, false),
            }
        }
    }
}

/// Median of `samples`, which must be non-empty.
fn median(samples: &mut [Duration]) -> Duration {
    assert!(!samples.is_empty(), "median needs at least one sample");
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    run(Scenario {
        label: "production",
        kind: ScenarioKind::Scheduled {
            identities: true,
            processor: true,
        },
    });
    run(Scenario {
        label: "no_processor",
        kind: ScenarioKind::Scheduled {
            identities: true,
            processor: false,
        },
    });
    run(Scenario {
        label: "no_identities",
        kind: ScenarioKind::Scheduled {
            identities: false,
            processor: true,
        },
    });
    run(Scenario {
        label: "fixed_schedule",
        kind: ScenarioKind::FixedSchedule,
    });
    run(Scenario {
        label: "request_rate",
        kind: ScenarioKind::RequestRate,
    });
}

fn run(scenario: Scenario) {
    let clock = Rc::new(SimClock::new());
    let label = scenario.label;
    let driver_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        // Warm every lazy path (observer construction, first session maps, the
        // record-processor task queue) before timing starts.
        for _ in 0..WARMUP_ITERATIONS {
            let _ = whole_run(&scenario, driver_clock.clone()).await;
        }

        let mut samples = Vec::with_capacity(TIMED_ITERATIONS);
        let mut checksum = String::new();
        for _ in 0..TIMED_ITERATIONS {
            let start = Instant::now();
            let result = whole_run(&scenario, driver_clock.clone()).await;
            samples.push(start.elapsed());
            checksum = result.checksum;
        }
        let median_ns = median(&mut samples).as_nanos() as u64;
        let min_ns = samples.first().map_or(0, |d| d.as_nanos() as u64);
        let max_ns = samples.last().map_or(0, |d| d.as_nanos() as u64);

        // One dedicated armed iteration for the deterministic instrument. It is
        // not timed: the allocator hook adds overhead to every allocation.
        reset_counters();
        ARMED.store(true, Ordering::Relaxed);
        let armed = whole_run(&scenario, driver_clock.clone()).await;
        let (allocations, bytes) = counters();
        ARMED.store(false, Ordering::Relaxed);
        assert_eq!(
            armed.checksum, checksum,
            "the armed iteration must produce the same content"
        );

        eprintln!(
            "{{\"scenario\":\"{label}\",\
             \"iterations\":{TIMED_ITERATIONS},\"warmup_iterations\":{WARMUP_ITERATIONS},\
             \"nanoseconds_median\":{median_ns},\"nanoseconds_min\":{min_ns},\
             \"nanoseconds_max\":{max_ns},\
             \"allocations\":{allocations},\"bytes\":{bytes},\
             \"checksum\":\"{checksum}\"}}"
        );
    });
    assert!(!outcome.deadlocked);
}
