// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Absolute agent-turn overhead gate: 500 turns, 10 kB observations, Full
//! channel/writer to tmpfs. The bound is fixed, not calibrated: 200 us p99.
//! `--diagnostic` is one instrumented session, explicitly NOT acceptance proof.
//! It observes public model/tool boundaries and persisted sink waits only;
//! private decide/record/apply and writer I/O subspans are not guessed.
//!
//! Acceptance remains a quiet-host wall-clock measurement: foreign
//! build load on a shared host moved the run median 10x, which no
//! percentile bound can absorb. Each session therefore probes the host first
//! (foreign cargo/rustc census plus machine-wide loadavg against the core
//! count). Every contaminated or unmeasurable session is non-acceptance,
//! even below the threshold, and the aggregate exits 2. Quiet over-threshold
//! sessions still fail hard. Only three measured quiet sessions within the
//! unchanged 200 us bound exit 0. `--diagnostic` also exits 2; `--self-test`
//! pins the four acceptance arms and unknown evidence.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use aiperf_core::clock::RealClock;
use aiperf_core::host_probe::host_contention::HostContention;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_engine::kernel::agent::history::ChatHistory;
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ModelClient, ScriptedModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::action::ModelCall;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::presets::{EchoToolDispatcher, echo_spec};
use aiperf_workloads::agent::state::AgentStateMachine;
use async_trait::async_trait;
use bytes::Bytes;

/// The fixed session length the gate measures.
const TURNS: usize = 500;
/// The fixed per-turn runner-overhead bound.
const THRESHOLD_NS: u128 = 200_000;

/// What one session's measurement can claim.
#[derive(Debug, PartialEq, Eq)]
enum SessionVerdict {
    /// p99 within the fixed bound on a measured quiet host.
    MeetsGate,
    /// Over the bound on a quiet host: the gate fails.
    Regressed,
    /// Affirmative host-contention evidence, regardless of the measured
    /// percentile: labelled non-acceptance, never counted as a pass.
    LoadContaminated,
    /// A required host input was unavailable: never acceptance evidence.
    ContaminatedUnknown,
}

fn classify_session(p99_ns: u128, host: &HostContention) -> SessionVerdict {
    if host.is_contended() {
        SessionVerdict::LoadContaminated
    } else if !host.is_measurable() {
        SessionVerdict::ContaminatedUnknown
    } else if p99_ns <= THRESHOLD_NS {
        SessionVerdict::MeetsGate
    } else {
        SessionVerdict::Regressed
    }
}

fn classify_bracketed(
    p99_ns: u128,
    before: &HostContention,
    after: &HostContention,
) -> SessionVerdict {
    if before.is_contended() || after.is_contended() {
        SessionVerdict::LoadContaminated
    } else if !before.is_measurable() || !after.is_measurable() {
        SessionVerdict::ContaminatedUnknown
    } else {
        classify_session(p99_ns, before)
    }
}

fn verdict_exit_code(verdict: &SessionVerdict) -> i32 {
    match verdict {
        SessionVerdict::MeetsGate => 0,
        SessionVerdict::Regressed => 101,
        SessionVerdict::LoadContaminated | SessionVerdict::ContaminatedUnknown => 2,
    }
}

fn apply_session(verdict: &SessionVerdict, exit_code: &mut i32) -> Result<(), i32> {
    let session_code = verdict_exit_code(verdict);
    if session_code == 101 {
        return Err(session_code);
    }
    *exit_code = (*exit_code).max(session_code);
    Ok(())
}

/// Acceptance pins for classification and the executed session-to-exit mapping.
/// Run explicitly via `--self-test` and before every measured invocation.
fn self_test(classify: impl Fn(u128, &HostContention) -> SessionVerdict) -> Result<(), String> {
    let quiet = HostContention {
        load_avg1: Some(0.2),
        runnable: Some(1),
        cores: 144,
        cargo_procs: Some(1),
        rustc_procs: Some(0),
    };
    let foreign_rustc = HostContention {
        rustc_procs: Some(12),
        ..quiet
    };
    let foreign_cargo = HostContention {
        cargo_procs: Some(3),
        ..quiet
    };
    let fresh_load = HostContention {
        runnable: Some(100),
        ..quiet
    };
    let heavy_load = HostContention {
        load_avg1: Some(72.0),
        ..quiet
    };
    let quiet_without_census = HostContention {
        cargo_procs: None,
        rustc_procs: None,
        ..quiet
    };
    let cases = [
        (
            "quiet under threshold",
            classify(150_000, &quiet),
            SessionVerdict::MeetsGate,
        ),
        (
            "quiet over threshold still fails the gate",
            classify(900_000, &quiet),
            SessionVerdict::Regressed,
        ),
        (
            "a foreign rustc fleet relabels",
            classify(900_000, &foreign_rustc),
            SessionVerdict::LoadContaminated,
        ),
        (
            "foreign cargo processes relabel",
            classify(900_000, &foreign_cargo),
            SessionVerdict::LoadContaminated,
        ),
        (
            "fresh runnable load labels before the mean rises",
            classify(900_000, &fresh_load),
            SessionVerdict::LoadContaminated,
        ),
        (
            "runqueue past half the cores relabels",
            classify(900_000, &heavy_load),
            SessionVerdict::LoadContaminated,
        ),
        (
            "missing census is contaminated-unknown",
            classify(900_000, &quiet_without_census),
            SessionVerdict::ContaminatedUnknown,
        ),
    ];
    for (name, actual, expected) in cases {
        if actual != expected || verdict_exit_code(&actual) != verdict_exit_code(&expected) {
            return Err(format!("{name}: {actual:?} != {expected:?}"));
        }
    }
    for (name, actual) in [
        (
            "contaminated below threshold",
            classify(150_000, &foreign_rustc),
        ),
        (
            "fresh runnable load below threshold",
            classify(150_000, &fresh_load),
        ),
        (
            "unknown below threshold",
            classify(150_000, &quiet_without_census),
        ),
    ] {
        if verdict_exit_code(&actual) != 2 {
            return Err(format!(
                "{name}: expected NOT_ACCEPTANCE exit 2, got {actual:?}"
            ));
        }
    }
    for p99 in [150_000, 900_000] {
        for (before, after, expected) in [
            (&quiet, &foreign_rustc, SessionVerdict::LoadContaminated),
            (&foreign_rustc, &quiet, SessionVerdict::LoadContaminated),
            (&quiet, &fresh_load, SessionVerdict::LoadContaminated),
            (&fresh_load, &quiet, SessionVerdict::LoadContaminated),
            (
                &quiet,
                &quiet_without_census,
                SessionVerdict::ContaminatedUnknown,
            ),
            (
                &quiet_without_census,
                &quiet,
                SessionVerdict::ContaminatedUnknown,
            ),
        ] {
            let actual = classify_bracketed(p99, before, after);
            if actual != expected || verdict_exit_code(&actual) != 2 {
                return Err(format!("bracketed evidence: {actual:?} != {expected:?}"));
            }
        }
        if classify_bracketed(p99, &quiet, &quiet) != classify(p99, &quiet) {
            return Err("quiet bracket must retain the fixed-threshold verdict".to_owned());
        }
    }
    if verdict_exit_code(&SessionVerdict::MeetsGate) != 0
        || verdict_exit_code(&SessionVerdict::Regressed) != 101
        || verdict_exit_code(&SessionVerdict::LoadContaminated) != 2
        || verdict_exit_code(&SessionVerdict::ContaminatedUnknown) != 2
    {
        return Err("the four-arm exit-code contract changed".to_owned());
    }
    for (verdict, expected_code, expected_result) in [
        (SessionVerdict::MeetsGate, 0, Ok(())),
        (SessionVerdict::Regressed, 0, Err(101)),
        (SessionVerdict::LoadContaminated, 2, Ok(())),
        (SessionVerdict::ContaminatedUnknown, 2, Ok(())),
    ] {
        let mut code = 0;
        let result = apply_session(&verdict, &mut code);
        if result != expected_result || code != expected_code {
            return Err(format!(
                "executed exit mapping: {verdict:?} -> {result:?}/{code}"
            ));
        }
    }
    let mut code = 0;
    for verdict in [SessionVerdict::LoadContaminated, SessionVerdict::MeetsGate] {
        if apply_session(&verdict, &mut code) != Ok(()) || code != 2 {
            return Err("a later quiet session erased non-acceptance".to_owned());
        }
    }
    println!(
        "agent_turn SELF_TEST ok: classification, executed exit mapping, and before/after pins"
    );
    Ok(())
}

fn terminal(result: AgentRunResult) -> aiperf_core::model::agent::trajectory::AgentOutcome {
    match result {
        AgentRunResult::Stopped(outcome) => outcome,
        other => panic!("benchmark should be admitted: {other:?}"),
    }
}

#[derive(Clone, Copy, Default)]
struct TurnPhases {
    completion_to_tool_ns: u128,
    tool_ns: u128,
    tool_to_next_model_ns: u128,
}
struct DiagnosticTimeline {
    current: Cell<usize>,
    model_returned: Cell<Option<Instant>>,
    tool_returned: Cell<Option<Instant>>,
    phases: RefCell<Vec<TurnPhases>>,
}
impl DiagnosticTimeline {
    fn new() -> Self {
        Self {
            current: Cell::new(0),
            model_returned: Cell::new(None),
            tool_returned: Cell::new(None),
            phases: RefCell::new(vec![TurnPhases::default(); TURNS]),
        }
    }
    fn next_model(&self, call: usize, now: Instant) {
        if let Some(previous) = self.tool_returned.get() {
            self.phases.borrow_mut()[call - 1].tool_to_next_model_ns =
                now.duration_since(previous).as_nanos();
        }
        self.current.set(call);
    }
    fn finish(&self, now: Instant) {
        self.phases.borrow_mut()[TURNS - 1].tool_to_next_model_ns = now
            .duration_since(self.tool_returned.get().unwrap())
            .as_nanos();
    }
    fn report(&self, path: &std::path::Path, samples: &[u128]) {
        // Inspection is after close/ack and outside the timed loop. This is
        // benchmark-only diagnostic I/O, never an AgentRunner code path.
        let text = std::fs::read_to_string(path.join("trajectory.jsonl")).unwrap();
        let mut waits = vec![Vec::<u64>::new(); TURNS];
        let mut current = 0usize;
        for line in text.lines() {
            let record: TrajectoryRecord = serde_json::from_str(line).unwrap();
            match record.event {
                TrajectoryEvent::ModelCallPlanned(event) => current = event.call.get() as usize,
                TrajectoryEvent::Waited(event) if event.kind == WaitKind::Sink => {
                    waits[current].push(event.ns)
                }
                _ => {}
            }
        }
        println!(
            "agent_turn DIAGNOSTIC_ONLY NOT_ACCEPTANCE private_phase_timings=unavailable blob_write_vs_channel_split=unavailable; upstream=completion_record/apply+decide+toolintent_submit; downstream=tool_record/apply+history+decide+modelintent_submit; trajectory_queue=unbounded current_native_sink_stall_ns=0 queue_depth=unobserved"
        );
        let phases = self.phases.borrow();
        for (turn, (sample, phase)) in samples.iter().zip(phases.iter()).enumerate() {
            let sink_ns: u64 = waits[turn].iter().sum();
            println!(
                "agent_turn DIAG turn={turn} overhead_ns={sample} completion_to_tool_ns={} tool_ns={} tool_to_next_model_ns={} sink_ns={sink_ns} sink_waits_ns={:?}",
                phase.completion_to_tool_ns,
                phase.tool_ns,
                phase.tool_to_next_model_ns,
                waits[turn]
            );
        }
    }
}
struct DiagnosticTools<'a> {
    inner: &'a EchoToolDispatcher,
    timeline: &'a DiagnosticTimeline,
}
#[async_trait(?Send)]
impl ToolDispatcher for DiagnosticTools<'_> {
    fn supports(&self, tool: &str) -> bool {
        self.inner.supports(tool)
    }
    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        let start = Instant::now();
        let index = self.timeline.current.get();
        self.timeline.phases.borrow_mut()[index].completion_to_tool_ns = start
            .duration_since(self.timeline.model_returned.get().unwrap())
            .as_nanos();
        let outcome = self.inner.dispatch(call, cx).await;
        let end = Instant::now();
        self.timeline.phases.borrow_mut()[index].tool_ns = end.duration_since(start).as_nanos();
        self.timeline.tool_returned.set(Some(end));
        outcome
    }
}
struct TimedClient {
    inner: ScriptedModelClient,
    last_return: RefCell<Option<Instant>>,
    overhead: RefCell<Vec<u128>>,
    diagnostic: Option<Rc<DiagnosticTimeline>>,
}
#[async_trait(?Send)]
impl ModelClient for TimedClient {
    async fn call(&self, call: &ModelCall, history: &ChatHistory) -> ModelCallOutcome {
        let enter = Instant::now();
        if let Some(previous) = *self.last_return.borrow() {
            self.overhead
                .borrow_mut()
                .push(enter.duration_since(previous).as_nanos());
        }
        if let Some(diagnostic) = &self.diagnostic {
            diagnostic.next_model(call.call.get() as usize, enter);
        }
        let outcome = self.inner.call(call, history).await;
        let returned = Instant::now();
        *self.last_return.borrow_mut() = Some(returned);
        if let Some(diagnostic) = &self.diagnostic {
            diagnostic.model_returned.set(Some(returned));
        }
        outcome
    }
}
fn main() {
    assert!(std::path::Path::new("/dev/shm").is_dir(), "tmpfs required");
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|argument| argument == "--self-test") {
        match self_test(classify_session) {
            Ok(()) => return,
            Err(failure) => panic!("agent_turn self-test failed: {failure}"),
        }
    }
    if args
        .iter()
        .any(|argument| argument == "--self-test-collapse-contamination")
    {
        // Negative control: pretending a measured compiler fleet is quiet
        // must turn the same acceptance pins red.
        self_test(|p99, host| {
            classify_session(
                p99,
                &HostContention {
                    load_avg1: Some(0.0),
                    runnable: Some(1),
                    cargo_procs: Some(1),
                    rustc_procs: Some(0),
                    ..*host
                },
            )
        })
        .expect_err("contamination-collapse mutation escaped the pins");
        println!("agent_turn MUTATION_CAUGHT contamination-collapse pins rejected the mutant");
        return;
    }
    self_test(classify_session)
        .unwrap_or_else(|failure| panic!("agent_turn self-test failed: {failure}"));
    let is_diagnostic = args.iter().any(|argument| argument == "--diagnostic");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let exit_code = runtime.block_on(async {
        let store = TrajectoryStore::new();
        let mut exit_code = if is_diagnostic { 2 } else { 0 };
        // Model calls and body assembly are excluded; fixture creation is outside
        // measurement. Acceptance keeps three sessions and the original workload.
        for run in 0..if is_diagnostic { 1 } else { 3 } {
            // Bracket the session with evidence snapshots; neither snapshot
            // claims to observe every intervening scheduling event.
            let host = HostContention::probe();
            println!(
                "agent_turn run={run} host load_avg1={:?} runnable={:?} cores={} cargo_procs={:?} rustc_procs={:?} class={}",
                host.load_avg1,
                host.runnable,
                host.cores,
                host.cargo_procs,
                host.rustc_procs,
                if host.is_contended() { "contended" } else if host.is_measurable() { "quiet" } else { "unknown" },
            );
            let directory = tempfile::tempdir_in("/dev/shm").unwrap();
            let spec = echo_spec(TURNS as u32, "bench").unwrap();
            let clock = RealClock::new();
            let diagnostic = is_diagnostic.then(|| Rc::new(DiagnosticTimeline::new()));
            let model = TimedClient { inner: ScriptedModelClient::echo_turns(TURNS as u32), last_return: RefCell::new(None), overhead: RefCell::new(Vec::with_capacity(TURNS)), diagnostic: diagnostic.clone() };
            let tools = EchoToolDispatcher::new(Bytes::from(vec![b'x'; 10_000]));
            let traced_tools = diagnostic.as_deref().map(|timeline| DiagnosticTools { inner: &tools, timeline });
            let dispatcher: &dyn ToolDispatcher = match &traced_tools { Some(traced) => traced, None => &tools };
            let sink = store.open(directory.path(), TrajectoryMode::Full, Default::default(), None).await.unwrap();
            let (machine, _) = AgentStateMachine::open(spec.clone(), AgentHeader { session_id: format!("bench-{run}"), path: AgentPath::root(), started_at_ns: aiperf_core::clock::Clock::now_ns(&*clock), definition_digest: spec.definition_digest.clone(), parent_call: None });
            let runner = AgentRunner::new(clock, &model, Some(dispatcher), sink.clone(), SessionCancel::eval());
            let outcome = terminal(runner.run(machine).await);
            let end = Instant::now();
            model.overhead.borrow_mut().push(end.duration_since(model.last_return.borrow().unwrap()).as_nanos());
            if let Some(diagnostic) = &diagnostic { diagnostic.finish(end); }
            assert_eq!(outcome.counters.model_calls as usize, TURNS, "runner outcome: {outcome:?}");
            assert_eq!(outcome.counters.tool_calls as usize, TURNS);
            // Close/fsync/hash ack and inspection are outside per-turn timing.
            Rc::clone(&sink).close().await.unwrap();
            let mut samples = model.overhead.into_inner();
            assert_eq!(samples.len(), TURNS);
            if let Some(diagnostic) = &diagnostic { diagnostic.report(directory.path(), &samples); }
            samples.sort_unstable();
            let p99 = samples[(samples.len() * 99).div_ceil(100) - 1];
            let median = (samples[249] + samples[250]) / 2;
            println!("agent_turn run={run} turns={TURNS} observation_bytes=10000 mode=Full median_ns={median} p99_ns={p99} threshold_ns={THRESHOLD_NS} diagnostic_only={is_diagnostic}");
            println!("agent_turn run={run} sorted_overhead_ns={samples:?}");
            println!("agent_turn run={run} diagnostics_wall_ns={} diagnostics_sink_stall_ns={}", outcome.ledger.wall_time_ns, outcome.ledger.sink_ns);
            let host_after = HostContention::probe();
            println!("agent_turn run={run} host_after={host_after:?}");
            if !is_diagnostic {
                let verdict = classify_bracketed(p99, &host, &host_after);
                apply_session(&verdict, &mut exit_code).unwrap_or_else(|_| panic!(
                    "fixed agent_turn runner overhead threshold exceeded on a quiet host (p99_ns={p99} threshold_ns={THRESHOLD_NS})"
                ));
                if verdict_exit_code(&verdict) == 2 {
                    let label = if verdict == SessionVerdict::LoadContaminated { "LOAD_CONTAMINATED" } else { "CONTAMINATED_UNKNOWN" };
                    println!("agent_turn run={run} verdict={label} NOT_ACCEPTANCE p99_ns={p99} threshold_ns={THRESHOLD_NS}");
                }
            }
        }
        exit_code
    });
    let label = if exit_code == 0 {
        "PASS"
    } else {
        "NOT_ACCEPTANCE"
    };
    println!("agent_turn VERDICT={label} exit={exit_code} threshold_ns={THRESHOLD_NS}");
    std::process::exit(exit_code);
}
