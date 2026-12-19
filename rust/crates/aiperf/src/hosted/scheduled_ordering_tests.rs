// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted scheduled-executor tests that observe behaviour, not authored phase metadata.

use super::*;
use std::collections::BTreeSet;

#[derive(Default)]
struct Timeline {
    submits: Vec<(i64, RequestId, String)>,
    cancels: Vec<(i64, RequestId)>,
    terminals: Vec<(i64, RequestId)>,
}

/// The engine deliberately keeps canceled requests live until a later terminal.
/// The host polls a participant timer at T before settling engine completions
/// at T. This driver follows that order, but never equates a cancel effect with
/// settlement.
fn drive_delayed(
    mut work: HostedWorkload,
    delay: i64,
) -> (crate::hosted::WorkloadReport, Timeline) {
    let mut engine = FakeEngine::new(Script::fixed(ms(1_000)));
    let mut timeline = Timeline::default();
    let mut acknowledgements = BTreeMap::<i64, Vec<RequestId>>::new();
    let mut now = 0;
    let mut output = work
        .start(
            instant(now),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    for _ in 0..10_000 {
        output = zero_delay_host(output, &mut work);
        for submit in &output.submits {
            timeline.submits.push((
                now,
                submit.id,
                submit.session.as_ref().unwrap().key.as_str().to_owned(),
            ));
        }
        for id in std::mem::take(&mut output.cancels) {
            timeline.cancels.push((now, id));
            acknowledgements.entry(now + delay).or_default().push(id);
        }
        let mut pending = engine.apply(now, output);
        if let Some(ids) = acknowledgements.remove(&now) {
            for id in ids {
                let request = engine
                    .live
                    .remove(&id)
                    .expect("cancel remains live until acknowledgement");
                pending.push(engine.terminal(id, now, &request, TerminalStatus::Canceled));
            }
        }
        pending.extend(engine.complete_due(now));
        for fact in &pending {
            if let Observation::Terminal { id, at, .. } = fact {
                timeline.terminals.push((at.as_nanos(), *id));
            }
        }
        if !pending.is_empty() {
            output = work
                .step(StepInput {
                    now: instant(now),
                    observations: &pending,
                    halt: None,
                })
                .unwrap();
            continue;
        }
        if work.is_finished() {
            let (digest, _) = engine.into_digest();
            let report = work
                .finish(digest, evidence())
                .unwrap_or_else(|failed| panic!("reconciliation failed: {:?}", failed.cause));
            return (report, timeline);
        }
        let timer = work.next_wakeup().unwrap().map(|at| at.as_nanos());
        now = [
            timer,
            engine.next_due(),
            acknowledgements.first_key_value().map(|(at, _)| *at),
        ]
        .into_iter()
        .flatten()
        .min()
        .expect("outstanding event");
        // Timers are polled before terminal acknowledgements at this instant.
        output = work
            .step(StepInput {
                now: instant(now),
                observations: &[],
                halt: None,
            })
            .unwrap();
    }
    panic!("host did not finish");
}

/// Drive two one-request phases through the delayed-acknowledgement host and
/// return the report, the two submissions and the first phase's terminal time.
fn two_phase_timeline(
    name: &str,
    first: PhaseSpec,
    second: PhaseSpec,
) -> (
    crate::hosted::WorkloadReport,
    (i64, RequestId),
    (i64, RequestId),
    i64,
) {
    let work = scheduled(
        name,
        vec![
            (first, simple_source(1, 1, 2, 1, None)),
            (second, simple_source(1, 1, 2, 1, None)),
        ],
    );
    let (report, timeline) = drive_delayed(work, ms(50));
    assert_eq!(timeline.submits.len(), 2);
    let (first_at, first_id, _) = timeline.submits[0].clone();
    let (second_at, second_id, _) = timeline.submits[1].clone();
    let first_terminal = timeline
        .terminals
        .iter()
        .find(|(_, id)| *id == first_id)
        .unwrap()
        .0;
    assert_eq!(first_at, 0);
    assert_ne!(first_id, second_id);
    (
        report,
        (first_at, first_id),
        (second_at, second_id),
        first_terminal,
    )
}

fn assert_membership(
    report: &crate::hosted::WorkloadReport,
    first: &RequestId,
    first_expected: bool,
    second: &RequestId,
) {
    let records = report.to_json()["records"].as_array().unwrap().clone();
    assert_eq!(records.len(), 2);
    for (id, expected) in [(first, first_expected), (second, true)] {
        let id_json = serde_json::json!(id.as_uuid_bytes());
        let record = records
            .iter()
            .find(|record| record["id"] == id_json)
            .unwrap();
        assert_eq!(
            record["in_results"], expected,
            "membership follows issuing phase, not completion order"
        );
    }
}

/// A seamless handoff overlaps a non-warmup predecessor: the second phase's
/// first dispatch precedes the first phase's terminal, and result membership
/// still follows the issuing phase. The predecessor is a profiling phase
/// excluded from results, because the scheduler hands off only from
/// non-warmup phases (see `warmup_to_profiling_is_a_barrier_not_an_overlap`).
#[test]
fn seamless_handoff_overlaps_and_preserves_exact_identity_membership() {
    let mut first = concurrency_phase("first", PhaseRoleSpec::Profiling, 1, 1);
    first.common_mut().exclude_from_results = true;
    let mut second = concurrency_phase("second", PhaseRoleSpec::Profiling, 1, 1);
    second.common_mut().seamless = true;
    let (report, (_, first_id), (second_at, second_id), first_terminal) =
        two_phase_timeline("review_seamless", first, second);
    assert!(
        second_at < first_terminal,
        "ignoring seamless must fail this overlap assertion"
    );
    assert_membership(&report, &first_id, false, &second_id);
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
}

/// Warmup -> profiling is a barrier, matching
/// AISim's profile barrier. Even when the profiling phase authors `seamless`,
/// its first dispatch comes only after the warmup phase's last completion, and
/// result membership is still exact.
#[test]
fn warmup_to_profiling_is_a_barrier_not_an_overlap() {
    let mut profiling = concurrency_phase("profiling", PhaseRoleSpec::Profiling, 1, 1);
    profiling.common_mut().seamless = true;
    let (report, (_, warm_id), (profile_at, profile_id), warm_terminal) = two_phase_timeline(
        "review_warmup_barrier",
        concurrency_phase("warmup", PhaseRoleSpec::Warmup, 1, 1),
        profiling,
    );
    assert!(
        profile_at >= warm_terminal,
        "profiling must not dispatch before the warmup phase has completed: \
         profile {profile_at} < warmup terminal {warm_terminal}"
    );
    assert_membership(&report, &warm_id, false, &profile_id);
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
}

#[test]
fn grace_cancels_every_live_id_and_successor_waits_for_delayed_terminals() {
    let mut phase = duration_concurrency_phase("first", PhaseRoleSpec::Profiling, 0.1, 4);
    phase.common_mut().grace_period = Some(0.05);
    let work = scheduled(
        "review_grace_wait",
        vec![
            (phase, simple_source(1, 1, 2, 1, None)),
            (
                concurrency_phase("second", PhaseRoleSpec::Profiling, 1, 1),
                simple_source(1, 1, 2, 1, None),
            ),
        ],
    );
    let (report, timeline) = drive_delayed(work, ms(100));
    let first_ids: BTreeSet<_> = timeline
        .submits
        .iter()
        .take(4)
        .map(|(_, id, _)| *id)
        .collect();
    let canceled: BTreeSet<_> = timeline.cancels.iter().map(|(_, id)| *id).collect();
    assert_eq!(first_ids.len(), 4);
    assert_eq!(
        canceled, first_ids,
        "every outstanding predecessor id is canceled exactly once"
    );
    assert_eq!(timeline.cancels.len(), 4);
    assert!(timeline.cancels.iter().all(|(at, _)| *at == ms(150)));
    let last = timeline
        .terminals
        .iter()
        .filter(|(_, id)| first_ids.contains(id))
        .map(|(at, _)| *at)
        .max()
        .unwrap();
    assert_eq!(last, ms(250));
    assert!(
        timeline.submits[4].0 >= last,
        "successor cannot start merely because cancels were emitted"
    );
    assert_eq!(report.ledger().by_status, [1, 0, 4, 0]);
    assert_eq!(report.simulation().unwrap().phases[0].requests_cancelled, 4);
}

#[test]
fn stopped_live_sessions_cancel_exact_ids_and_wait_for_real_terminals() {
    let mut first = duration_concurrency_phase("first", PhaseRoleSpec::Profiling, 0.1, 4);
    first.common_mut().sessions = Some(2.into());
    first.common_mut().grace_period = Some(0.0);
    let work = scheduled(
        "review_live_session_stop",
        vec![
            (first, simple_source(1, 3, 2, 1, Some(0.0))),
            (
                concurrency_phase("second", PhaseRoleSpec::Profiling, 1, 1),
                simple_source(1, 1, 2, 1, None),
            ),
        ],
    );
    let (report, timeline) = drive_delayed(work, ms(100));
    // Both admitted sessions have a live first turn and two owed turns when
    // the explicit stop deadline fires. Count-only admission is tested below;
    // this separate case exercises cancellation of genuinely live sessions.
    assert_eq!(timeline.submits.len(), 3);
    assert!(timeline.submits[..2].iter().all(|(at, _, _)| *at == 0));
    let live: BTreeSet<_> = timeline.submits[..2].iter().map(|(_, id, _)| *id).collect();
    let canceled: BTreeSet<_> = timeline.cancels.iter().map(|(_, id)| *id).collect();
    assert_eq!(live.len(), 2);
    assert_eq!(canceled, live);
    assert_eq!(timeline.cancels.len(), 2);
    assert!(timeline.cancels.iter().all(|(at, _)| *at == ms(100)));
    let terminals: Vec<_> = timeline
        .terminals
        .iter()
        .filter(|(_, id)| live.contains(id))
        .collect();
    assert_eq!(terminals.len(), 2);
    assert!(terminals.iter().all(|(at, _)| *at == ms(200)));
    assert!(
        timeline.submits[2].0 >= ms(200),
        "stopped sessions cannot finalize on cancellation intent alone"
    );
    let first = &report.simulation().unwrap().phases[0];
    assert_eq!(first.sessions_started, 2);
    assert_eq!(first.requests_sent, 2);
    assert_eq!(first.requests_cancelled, 2);
    assert_eq!(report.ledger().by_status, [1, 0, 2, 0]);
}

#[test]
fn session_bound_drains_owed_turns_before_successor_without_abandonment() {
    let mut first = concurrency_phase("first", PhaseRoleSpec::Profiling, 1, 4);
    first.common_mut().requests = None;
    first.common_mut().sessions = Some(2.into());
    let work = scheduled(
        "review_session_wait",
        vec![
            (first, simple_source(1, 3, 2, 1, Some(0.0))),
            (
                concurrency_phase("second", PhaseRoleSpec::Profiling, 1, 1),
                simple_source(1, 1, 2, 1, None),
            ),
        ],
    );
    let (report, timeline) = drive_delayed(work, ms(100));
    assert_eq!(timeline.submits.len(), 7);
    assert!(
        timeline.cancels.is_empty(),
        "session count limits admissions; it is not a cancellation deadline"
    );
    let owed: BTreeSet<_> = timeline.submits[..6].iter().map(|(_, id, _)| *id).collect();
    assert_eq!(owed.len(), 6);
    let last = timeline
        .terminals
        .iter()
        .filter(|(_, id)| owed.contains(id))
        .map(|(at, _)| *at)
        .max()
        .unwrap();
    assert_eq!(last, ms(3_000));
    assert!(
        timeline.submits[6].0 >= last,
        "all owed terminals precede successor issuance"
    );
    assert_eq!(report.simulation().unwrap().phases[0].sessions_started, 2);
    assert_eq!(report.ledger().by_status, [7, 0, 0, 0]);
}

#[test]
fn configured_cancellation_threshold_counts_the_canceled_acknowledgement() {
    for status in [
        TerminalStatus::Failed,
        TerminalStatus::Rejected,
        TerminalStatus::Canceled,
    ] {
        let mut phase = fixed_threshold_phase(0.1);
        phase.common_mut().cancellation = Some(CancellationSpec {
            rate: 100.0,
            delay: 0.001,
        });
        let work = scheduled(
            "review_status_threshold",
            vec![(phase, fixed_source_n(100, 1.0, 2, 1))],
        );
        let mut script = match status {
            TerminalStatus::Failed => Script::fixed(ms(0)).status(|_| TerminalStatus::Failed),
            TerminalStatus::Rejected => Script::fixed(ms(0)).status(|_| TerminalStatus::Rejected),
            TerminalStatus::Canceled => Script::fixed(ms(10)).status(|_| TerminalStatus::Canceled),
            _ => panic!("unexpected test case"),
        };
        // Failed/Rejected terminals are emitted immediately, before their
        // configured cancel. The Canceled case uses the ordinary cancellation
        // acknowledgement and removes the request, so no later output exists.
        script.drop_cancels = status != TerminalStatus::Canceled;
        let (result, trace) = drive_scripted(work, script);
        assert!(
            trace.terminals.contains(&status),
            "engine actually emitted the tested status"
        );
        // Every case authored configured cancellation. A physical Canceled
        // acknowledgement therefore normalizes to Failed/499, not workload
        // cancellation; it must breach the same threshold as the error cases.
        let failed = match result {
            Err(failed) => failed,
            Ok(_) => panic!("all configured cancellation/error cases must breach the threshold"),
        };
        let crate::hosted::FailureCause::Aborted(crate::hosted::AbortCause::Participant(reason)) =
            &failed.cause
        else {
            panic!("wrong cause: {:?}", failed.cause);
        };
        assert!(
            reason.contains("execution"),
            "runtime failures are not lowering: {reason}"
        );
        assert!(!reason.contains("lowering"));
        assert!(reason.contains("failed_request_threshold"));
        assert!(reason.contains("10/10"));
    }
}

/// A `Failed` or `Rejected` terminal stamped after the instant AIPerf decided a
/// configured cancel is engine work past the cancel: the engine owes `Canceled`
/// for work a cancel already claimed, so the seam refuses it instead of
/// counting it toward the failed-request threshold.
#[test]
fn a_terminal_after_a_configured_cancel_is_refused_not_counted() {
    fn failed(_: u64) -> TerminalStatus {
        TerminalStatus::Failed
    }
    fn rejected(_: u64) -> TerminalStatus {
        TerminalStatus::Rejected
    }
    for status in [TerminalStatus::Failed, TerminalStatus::Rejected] {
        let mut phase = fixed_threshold_phase(0.1);
        phase.common_mut().cancellation = Some(CancellationSpec {
            rate: 100.0,
            delay: 0.001,
        });
        let work = scheduled(
            "review_status_after_cancel",
            vec![(phase, fixed_source_n(100, 1.0, 2, 1))],
        );
        let emit = match status {
            TerminalStatus::Failed => failed,
            _ => rejected,
        };
        let mut script = Script::fixed(ms(10)).status(emit);
        script.drop_cancels = true;
        let (result, trace) = drive_scripted(work, script);
        assert!(
            trace.terminals.contains(&status),
            "engine actually emitted the tested status"
        );
        let failed = match result {
            Err(failed) => failed,
            Ok(_) => panic!("{status:?} at 10 ms after a cancel at 1 ms must be refused"),
        };
        assert!(
            matches!(
                failed.cause,
                crate::hosted::FailureCause::Aborted(crate::hosted::AbortCause::Contract(
                    crate::hosted::ContractViolation::PastCancellation { .. }
                ))
            ),
            "{status:?}: {:?}",
            failed.cause
        );
    }
}

fn artifact_bytes(root: &std::path::Path) -> BTreeMap<String, Vec<u8>> {
    let dir = aiperf_core::model::metrics::phase_export_dir(root, "profiling").unwrap();
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (
                entry.file_name().to_str().unwrap().to_owned(),
                std::fs::read(entry.path()).unwrap(),
            )
        })
        .collect()
}

#[test]
fn adaptive_artifacts_and_report_are_byte_identical_across_wall_epochs() {
    let run = |root: &std::path::Path| {
        let work = crate::hosted::scheduled::ScheduledRun::new(7)
            .artifact_dir(root.to_owned())
            .phase(
                adaptive_concurrency_phase(10.0),
                simple_source(1, 1, 2, 1, None),
            )
            .participant(disclosure())
            .unwrap();
        let mut script = Script::fixed(ms(10));
        script.latency_per_live_ns = ms(40);
        let report = run_scripted(work, script);
        let adaptive = report
            .simulation()
            .unwrap()
            .adaptive
            .as_ref()
            .unwrap()
            .clone();
        assert_eq!(adaptive.status, "completed");
        assert_eq!(adaptive.correlation.wall_clock_origin_ns, None);
        assert_eq!(adaptive.correlation.runtime_origin_ns, Some(0));

        let artifacts = artifact_bytes(root);
        let events: Vec<serde_json::Value> =
            std::str::from_utf8(&artifacts["adaptive_scale_events.jsonl"])
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
        assert!(
            events
                .iter()
                .any(|event| { event["event"] == "sustain_started" })
        );
        assert!(
            events
                .iter()
                .any(|event| { event["event"] == "adaptive_complete" })
        );
        let mut previous_timestamp_ns = 0;
        for event in &events {
            let timestamp_ns = event["timestamp_ns"]
                .as_i64()
                .expect("schema-v2 event timestamp_ns remains an integer");
            assert_eq!(event["timestamp"].as_i64(), Some(timestamp_ns));
            assert!(event["timestamp_utc"].is_null(), "{event}");
            assert!(
                (0..=ms(10_000)).contains(&timestamp_ns),
                "event timestamp escaped the deterministic phase bounds: {event}"
            );
            assert!(
                timestamp_ns >= previous_timestamp_ns,
                "event timestamps regressed: {event}"
            );
            previous_timestamp_ns = timestamp_ns;
        }

        let summary: serde_json::Value =
            serde_json::from_slice(&artifacts["adaptive_scale_summary.json"]).unwrap();
        assert_eq!(summary["schema_version"], 2);
        assert_eq!(summary["status"], "completed");
        assert!(summary["sustain_started_at"].is_null());
        assert!(summary["sustain_windows"].as_u64().unwrap() >= 1);
        let candidates = summary["candidates"].as_array().unwrap();
        assert!(
            candidates.len() >= 3,
            "proof must cross discovery and sustain candidates: {summary}"
        );
        for candidate in candidates {
            let start_ns = candidate["start_ns"].as_i64().unwrap();
            let end_ns = candidate["end_ns"].as_i64().unwrap();
            assert!((0..=ms(10_000)).contains(&start_ns), "{candidate}");
            assert!((start_ns..=ms(10_000)).contains(&end_ns), "{candidate}");
            assert!(candidate["start_ts"].is_null(), "{candidate}");
            assert!(candidate["end_ts"].is_null(), "{candidate}");
        }
        (serde_json::to_vec(&report.to_json()).unwrap(), artifacts)
    };
    let one = tempfile::tempdir().unwrap();
    let two = tempfile::tempdir().unwrap();
    // Epochs are observed only by this proof, never by the hosted workload.
    let epoch_one = std::time::SystemTime::now();
    let first = run(one.path());
    let epoch_two = std::time::SystemTime::now();
    assert_ne!(
        epoch_one, epoch_two,
        "proof must straddle distinct host epochs"
    );
    let second = run(two.path());
    assert!(!first.1.is_empty());
    assert_eq!(
        first, second,
        "all adaptive artifact bytes and report must ignore host epochs"
    );
}

#[test]
fn adaptive_requires_explicit_absolute_directory() {
    for dir in [
        None,
        Some(std::path::PathBuf::new()),
        Some("relative".into()),
    ] {
        let mut run = crate::hosted::scheduled::ScheduledRun::new(7).phase(
            adaptive_concurrency_phase(3.5),
            simple_source(1, 1, 2, 1, None),
        );
        if let Some(dir) = dir {
            run = run.artifact_dir(dir);
        }
        let mut work = run.participant(disclosure()).unwrap();
        assert!(matches!(work.start(instant(0),
    aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),), Err(crate::hosted::EmbedError::Unsupported { what, .. }) if what == "adaptive artifact directory"));
    }
}

#[test]
fn public_preparation_runs_the_real_scheduled_factory_and_reconciles() {
    let text = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:1}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 2}\n";
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(text),
            overrides: {
                let mut value: aiperf_workloads::hosted::RunOverrides = Default::default();
                value.random_seed = Some(7);
                value
            },
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Scheduled
    );
    let work = prepared.participant(disclosure()).unwrap();
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(10)));
    // finish() reconciles this independently built engine ledger. A placeholder
    // factory fails at start; a live/fallback dispatch cannot populate it.
    assert_eq!(trace.submitted_at.len(), 2);
    assert_eq!(trace.terminals, [TerminalStatus::Completed; 2]);
    assert_eq!(report.ledger().submitted, 2);
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    assert_eq!(report.simulation().unwrap().phases[0].requests_sent, 2);
    let records = report.to_json()["records"].as_array().unwrap().clone();
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|record| record["in_results"] == true));
}

/// The public preparation path carries each authored phase's identity into
/// the rows it exports: the warmup as authored phase 0, the profiling phase
/// as authored phase 1 and the first profiling phase.
#[test]
fn public_preparation_rows_carry_their_authored_phase_identity() {
    let text = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:1}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  phases:\n    - {name: warmup, kind: warmup, type: concurrency, concurrency: 1, requests: 2}\n    - {name: profiling, type: concurrency, concurrency: 1, requests: 3}\n";
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(text),
            overrides: {
                let mut value: aiperf_workloads::hosted::RunOverrides = Default::default();
                value.random_seed = Some(7);
                value
            },
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Scheduled
    );
    let work = prepared.participant(disclosure()).unwrap();
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(10)));
    assert_eq!(trace.identities.len(), 5);
    let json = report.to_json();
    let records = json["records"].as_array().unwrap();
    assert_eq!(records.len(), 5);
    // The warmup barrier drains before profiling issues, so submission order
    // is phase order.
    for (position, (id, _, _)) in trace.identities.iter().enumerate() {
        let wire_id = serde_json::json!(id.as_uuid_bytes());
        let row = records
            .iter()
            .find(|row| row["id"] == wire_id)
            .unwrap_or_else(|| panic!("no row for {id:?}"));
        let expected = if position < 2 {
            authored_columns("warmup", 0, "warmup", "warmup", None)
        } else {
            authored_columns("profiling", 1, "profiling", "profiling", Some(0))
        };
        assert_eq!(phase_columns(row), expected, "{row}");
    }
}

#[test]
fn delayed_dispatch_consumes_its_own_issued_scope_after_successor_issue() {
    let source = simple_source(1, 1, 2, 1, None);
    let work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::once(move |_, executor| {
            Box::pin(async move {
                use crate::hosted::executor::IssuedScope;
                use aiperf_core::model::exchange::credit::CreditPhase;
                let mut warm_source = source(0);
                let mut profile_source = source(1);
                let warm_session = warm_source
                    .next(None)
                    .map_err(crate::hosted::corpus::native)?;
                let profile_session = profile_source
                    .next(None)
                    .map_err(crate::hosted::corpus::native)?;
                let warm = warm_session
                    .build_first_turn(
                        None,
                        TurnBuildOptions {
                            phase: CreditPhase::Warmup,
                            ..Default::default()
                        },
                    )
                    .map_err(crate::hosted::corpus::native)?;
                let profile = profile_session
                    .build_first_turn(
                        None,
                        TurnBuildOptions {
                            phase: CreditPhase::Profiling,
                            ..Default::default()
                        },
                    )
                    .map_err(crate::hosted::corpus::native)?;
                // Match synchronous phase-local arrival callbacks, but intentionally
                // withhold polling the warmup future until the successor has issued.
                executor.state.borrow_mut().issued_scopes.insert(
                    RequestId::from_uuid_bytes(*warm.uuid.as_bytes()),
                    IssuedScope {
                        issued_ns: 0,
                        has_credit_timestamp: true,
                        worker_drop_ns: None,
                        authored_schedule_ns: None,
                        authored_schedule_at_ns: None,
                        in_results: false,
                        collect_adaptive: false,
                        scheduled_phase: Some(record_phase(
                            aiperf_core::model::metrics::Phase::Warmup,
                            "warmup",
                            0,
                            None,
                        )),
                    },
                );
                executor.state.borrow_mut().issued_scopes.insert(
                    RequestId::from_uuid_bytes(*profile.uuid.as_bytes()),
                    IssuedScope {
                        issued_ns: 0,
                        has_credit_timestamp: true,
                        worker_drop_ns: None,
                        authored_schedule_ns: None,
                        authored_schedule_at_ns: None,
                        in_results: true,
                        collect_adaptive: false,
                        scheduled_phase: Some(record_phase(
                            aiperf_core::model::metrics::Phase::Profiling,
                            "profiling",
                            1,
                            Some(0),
                        )),
                    },
                );
                executor
                    .execute_scheduled_turn(warm, &|_| {}, None, Default::default())
                    .await
                    .map_err(|error| crate::hosted::EmbedError::Execution(error.into()))?;
                executor
                    .execute_scheduled_turn(profile, &|_| {}, None, Default::default())
                    .await
                    .map_err(|error| crate::hosted::EmbedError::Execution(error.into()))?;
                Ok(())
            })
        }),
        disclosure(),
    );
    let report = run_scripted(work, Script::fixed(ms(10)));
    let records = report.to_json()["records"].as_array().unwrap().clone();
    let warm_id = serde_json::json!(deterministic_uuid("session-0-0", 0).into_bytes());
    let profile_id = serde_json::json!(deterministic_uuid("session-1-0", 0).into_bytes());
    let warm_row = records
        .iter()
        .find(|record| record["id"] == warm_id)
        .unwrap();
    let profile_row = records
        .iter()
        .find(|record| record["id"] == profile_id)
        .unwrap();
    assert_eq!(warm_row["in_results"], false);
    assert_eq!(profile_row["in_results"], true);
    // Each record exports its own issuing phase's columns, not those of the
    // successor that issued before the warmup turn was polled.
    assert_eq!(
        phase_columns(warm_row),
        [
            serde_json::json!("warmup"),
            serde_json::json!(0),
            serde_json::json!("warmup"),
            serde_json::json!("warmup"),
            serde_json::Value::Null,
        ],
        "{warm_row}"
    );
    assert_eq!(
        phase_columns(profile_row),
        [
            serde_json::json!("profiling"),
            serde_json::json!(1),
            serde_json::json!("profiling"),
            serde_json::json!("profiling"),
            serde_json::json!(0),
        ],
        "{profile_row}"
    );
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
}

#[test]
fn phase_terminal_barrier_excludes_never_registered_and_withdrawn_ids() {
    let source = simple_source(1, 1, 2, 1, None);
    let work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::once(move |_, executor| {
            Box::pin(async move {
                let mut source = source(0);
                let session = source.next(None).map_err(crate::hosted::corpus::native)?;
                let turn = session
                    .build_first_turn(None, Default::default())
                    .map_err(crate::hosted::corpus::native)?;
                let id = RequestId::from_uuid_bytes(*turn.uuid.as_bytes());
                executor.state.borrow_mut().issued_scopes.insert(
                    id,
                    crate::hosted::executor::IssuedScope {
                        issued_ns: 0,
                        has_credit_timestamp: true,
                        worker_drop_ns: None,
                        authored_schedule_ns: None,
                        authored_schedule_at_ns: None,
                        in_results: true,
                        collect_adaptive: false,
                        scheduled_phase: Some(record_phase(
                            aiperf_core::model::metrics::Phase::Profiling,
                            "profiling",
                            0,
                            Some(0),
                        )),
                    },
                );
                let cancel = tokio_util::sync::CancellationToken::new();
                cancel.cancel();
                let outcome = executor
                    .execute_scheduled_turn(turn, &|_| {}, None, cancel)
                    .await
                    .map_err(|error| crate::hosted::EmbedError::Execution(error.into()))?;
                assert!(
                    outcome.is_none(),
                    "same-batch withdrawal has no engine terminal"
                );
                let issued = [id, RequestId::from_uuid_bytes([0xff; 16])]
                    .into_iter()
                    .collect();
                executor.wait_for_terminals(&issued).await?;
                Ok(())
            })
        }),
        disclosure(),
    );
    let (report, trace) = run_scripted_with(work, Script::fixed(ms(10)));
    assert!(trace.submitted_at.is_empty());
    assert!(trace.terminals.is_empty());
    assert_eq!(
        report.ledger().submitted,
        1,
        "ledger registrations include local-only withdrawals"
    );
    assert_eq!(report.ledger().withdrawn, 1);
    assert_eq!(
        report.ledger().by_status,
        [0; 4],
        "no physical engine terminal exists"
    );
}

#[test]
fn noncredit_source_offset_stays_at_issue_while_both_start_callbacks_follow_transport() {
    use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    for cancellable in [false, true] {
        for start_ms in [5, 8] {
            let source = simple_source(1, 1, 2, 1, None);
            let starts = Arc::new(AtomicUsize::new(0));
            let seen = starts.clone();
            let mut work = HostedWorkload::scripted(
                crate::hosted::reactor::BodyFactory::once(move |clock, executor| {
                    Box::pin(async move {
                        aiperf_core::clock::Clock::sleep(clock, ms(3)).await;
                        let mut source = source(0);
                        let session = source.next(None).map_err(crate::hosted::corpus::native)?;
                        let mut turn = session
                            .build_first_turn(None, Default::default())
                            .map_err(crate::hosted::corpus::native)?;
                        turn.timestamp_ms = Some(0.0);
                        let id = RequestId::from_uuid_bytes(*turn.uuid.as_bytes());
                        executor.state.borrow_mut().issued_scopes.insert(
                            id,
                            crate::hosted::executor::IssuedScope {
                                issued_ns: ms(3),
                                has_credit_timestamp: false,
                                worker_drop_ns: None,
                                authored_schedule_ns: Some(0),
                                authored_schedule_at_ns: None,
                                in_results: true,
                                collect_adaptive: false,
                                scheduled_phase: Some(record_phase(
                                    aiperf_core::model::metrics::Phase::Profiling,
                                    "profiling",
                                    0,
                                    Some(0),
                                )),
                            },
                        );
                        let dispatcher = crate::hosted::scheduled::EmbedDispatcher {
                            executor: executor.clone(),
                        };
                        assert!(dispatcher.supports_transport_start());
                        let on_start = |at| {
                            assert_eq!(at, ms(start_ms));
                            assert_eq!(seen.fetch_add(1, Ordering::SeqCst), 0);
                        };
                        let on_first = |ttft| {
                            assert_eq!(ttft, ms(10));
                            assert_eq!(seen.load(Ordering::SeqCst), 1);
                        };
                        let outcome = if cancellable {
                            dispatcher
                                .dispatch_turn_cancellable_with_start(
                                    turn,
                                    executor.observer.as_ref(),
                                    &on_first,
                                    &on_start,
                                    Default::default(),
                                )
                                .await
                                .map_err(crate::hosted::corpus::native)?
                                .expect("not canceled")
                        } else {
                            dispatcher
                                .dispatch_turn_with_start(
                                    turn,
                                    executor.observer.as_ref(),
                                    &on_first,
                                    &on_start,
                                )
                                .await
                                .map_err(crate::hosted::corpus::native)?
                        };
                        assert_eq!(outcome.start_ns, ms(start_ms));
                        assert_eq!(seen.load(Ordering::SeqCst), 1);
                        Ok(())
                    })
                }),
                disclosure(),
            );
            let first = work
                .start(
                    instant(0),
                    aiperf_results::metrics::native_report_observer_factory(),
                    aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
                )
                .unwrap();
            assert!(first.submits.is_empty());
            let ready = work
                .step(crate::hosted::StepInput {
                    now: instant(ms(3)),
                    observations: &[],
                    halt: None,
                })
                .unwrap();
            let request = &ready.submits[0];
            assert_eq!(starts.load(Ordering::SeqCst), 0);
            let apply = |work: &mut HostedWorkload, at, facts: &[Observation]| {
                work.step(crate::hosted::StepInput {
                    now: instant(at),
                    observations: facts,
                    halt: None,
                })
                .unwrap()
            };
            apply(
                &mut work,
                ms(start_ms),
                &[Observation::TransportStarted {
                    id: request.id,
                    at: instant(ms(start_ms)),
                }],
            );
            assert_eq!(
                starts.load(Ordering::SeqCst),
                1,
                "callback must precede send, admission, and terminal"
            );
            apply(
                &mut work,
                ms(start_ms),
                &[Observation::RequestSent {
                    id: request.id,
                    at: instant(ms(start_ms)),
                }],
            );
            apply(
                &mut work,
                ms(start_ms + 1),
                &[Observation::EngineArrived {
                    id: request.id,
                    at: instant(ms(start_ms + 1)),
                }],
            );
            apply(
                &mut work,
                ms(start_ms + 2),
                &[Observation::Admitted {
                    id: request.id,
                    at: instant(ms(start_ms + 2)),
                    reused_tokens: 0,
                }],
            );
            apply(
                &mut work,
                ms(start_ms + 10),
                &[
                    Observation::Token {
                        id: request.id,
                        at: instant(ms(start_ms + 10)),
                        token_id: 7,
                    },
                    Observation::Terminal {
                        id: request.id,
                        at: instant(ms(start_ms + 10)),
                        status: TerminalStatus::Completed,
                        echo: TerminalEcho {
                            arrival: instant(ms(start_ms + 1)),
                            input_tokens: 2,
                        },
                        usage: Default::default(),
                        cause: None,
                    },
                ],
            );
            let mut engine = LedgerDigestBuilder::new();
            engine
                .record(
                    request.id,
                    TerminalStatus::Completed,
                    instant(ms(start_ms + 10)),
                    1,
                )
                .unwrap();
            let raw = work
                .finish(engine.finish(), evidence())
                .unwrap_or_else(|failed| panic!("{:?}", failed.cause))
                .to_json();
            let row = &raw["records"][0];
            let record: aiperf_core::model::metrics::RecordIngest =
                serde_json::from_value(row["metrics"].clone()).unwrap();
            assert_eq!(
                record.admit_ns, None,
                "the explicitly noncredit stand-in must not acquire a fabricated credit"
            );
            assert_eq!(record.credit_drop_ns, None);
            assert_eq!(record.start_ns, ms(start_ms));
            assert!(
                record.metric_overrides.contains(&(
                    aiperf_core::model::report::metric_tag::MetricTagId::ReplaySendScheduleOffset,
                    aiperf_core::model::metrics::value::MetricValue::Finite(ms(3) as f64),
                )),
                "{record:?}"
            );
            assert!(
                row["simulation_timing"]["schedule_to_transport_ns"].is_null(),
                "raw authored coordinates alone do not establish an absolute target"
            );
            assert_eq!(
                row["simulation_timing"]["ready_to_transport_ns"],
                ms(start_ms - 3)
            );
        }
    }
}

#[test]
fn cancellable_scheduled_dispatch_before_start_never_calls_transport_callback() {
    use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let source = simple_source(1, 1, 2, 1, None);
    let starts = Arc::new(AtomicUsize::new(0));
    let seen = starts.clone();
    let cancellation = tokio_util::sync::CancellationToken::new();
    let cancel = cancellation.clone();
    let mut work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::once(move |_, executor| {
            Box::pin(async move {
                let mut source = source(0);
                let session = source.next(None).map_err(crate::hosted::corpus::native)?;
                let turn = session
                    .build_first_turn(None, Default::default())
                    .map_err(crate::hosted::corpus::native)?;
                let id = RequestId::from_uuid_bytes(*turn.uuid.as_bytes());
                executor.state.borrow_mut().issued_scopes.insert(
                    id,
                    crate::hosted::executor::IssuedScope {
                        issued_ns: 0,
                        has_credit_timestamp: true,
                        worker_drop_ns: None,
                        authored_schedule_ns: None,
                        authored_schedule_at_ns: None,
                        in_results: true,
                        collect_adaptive: false,
                        scheduled_phase: Some(record_phase(
                            aiperf_core::model::metrics::Phase::Profiling,
                            "profiling",
                            0,
                            Some(0),
                        )),
                    },
                );
                let dispatcher = crate::hosted::scheduled::EmbedDispatcher {
                    executor: executor.clone(),
                };
                let result = dispatcher
                    .dispatch_turn_cancellable_with_start(
                        turn,
                        executor.observer.as_ref(),
                        &|_| panic!("unsent request has no token"),
                        &|_| {
                            seen.fetch_add(1, Ordering::SeqCst);
                        },
                        cancel,
                    )
                    .await
                    .map_err(crate::hosted::corpus::native)?;
                assert!(result.is_none());
                Ok(())
            })
        }),
        disclosure(),
    );
    let ready = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert_eq!(ready.submits.len(), 1);
    cancellation.cancel();
    let actions = work
        .step(crate::hosted::StepInput {
            now: instant(ms(1)),
            observations: &[],
            halt: None,
        })
        .unwrap();
    assert_eq!(actions.cancels, [ready.submits[0].id]);
    assert!(!work.is_finished());
    work.step(crate::hosted::StepInput {
        now: instant(ms(1)),
        observations: &[Observation::WithdrawnBeforeDispatch {
            id: ready.submits[0].id,
            at: instant(ms(1)),
        }],
        halt: None,
    })
    .unwrap();
    assert!(work.is_finished());
    assert_eq!(starts.load(Ordering::SeqCst), 0);
    let report = work
        .finish(LedgerDigestBuilder::new().finish(), evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_eq!(report.ledger().withdrawn, 1);
    assert_eq!(report.ledger().by_status, [0; 4]);
    assert!(report.to_json()["records"][0]["metrics"].is_null());
}

#[test]
fn actual_fixed_schedule_keeps_its_credit_and_native_offset_when_transport_is_delayed() {
    use aiperf_core::model::metrics::{RecordIngest, value::MetricValue};
    use aiperf_core::model::report::metric_tag::MetricTagId;
    for (origin, authored_ms) in [(0, 0), (0, 123), (ms(100), 0), (ms(100), 123)] {
        for delay in [ms(5), ms(8)] {
            let mut work = scheduled(
                "fixed_delayed_transport",
                vec![(
                    fixed_schedule_phase("profiling", PhaseRoleSpec::Profiling),
                    fixed_source(&[("entry", authored_ms as f64)], 2, 1),
                )],
            );
            let ready = work
                .start(
                    instant(origin),
                    aiperf_results::metrics::native_report_observer_factory(),
                    aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
                )
                .unwrap();
            assert_eq!(ready.submits.len(), 1);
            let request = &ready.submits[0];
            assert_eq!(request.ready_at, instant(origin));
            let start = origin + delay;
            for fact in [
                Observation::TransportStarted {
                    id: request.id,
                    at: instant(start),
                },
                Observation::RequestSent {
                    id: request.id,
                    at: instant(start),
                },
                Observation::EngineArrived {
                    id: request.id,
                    at: instant(start),
                },
            ] {
                let output = work
                    .step(StepInput {
                        now: instant(start),
                        observations: &[fact],
                        halt: None,
                    })
                    .unwrap();
                assert!(output.submits.is_empty());
                assert!(output.cancels.is_empty());
            }
            let end = start + ms(10);
            work.step(StepInput {
                now: instant(end),
                observations: &[
                    Observation::Token {
                        id: request.id,
                        at: instant(end),
                        token_id: 7,
                    },
                    Observation::Terminal {
                        id: request.id,
                        at: instant(end),
                        status: TerminalStatus::Completed,
                        echo: TerminalEcho {
                            arrival: instant(start),
                            input_tokens: 2,
                        },
                        usage: Default::default(),
                        cause: None,
                    },
                ],
                halt: None,
            })
            .unwrap();
            assert!(work.is_finished());
            let mut ledger = LedgerDigestBuilder::new();
            ledger
                .record(request.id, TerminalStatus::Completed, instant(end), 1)
                .unwrap();
            let raw = work
                .finish(ledger.finish(), evidence())
                .unwrap_or_else(|failed| panic!("{:?}", failed.cause))
                .to_json();
            let row = &raw["records"][0];
            let record: RecordIngest = serde_json::from_value(row["metrics"].clone()).unwrap();
            assert_eq!(
                record.admit_ns,
                Some(0),
                "real fixed entries pass through source credit admission"
            );
            assert_eq!(
                record.credit_drop_ns, None,
                "credit issue does not prove a worker hop"
            );
            assert_eq!(record.start_ns, delay);
            assert_eq!(record.latency_ns(), ms(10));
            assert!(
                record.metric_overrides.contains(&(
                    MetricTagId::ReplaySendScheduleOffset,
                    MetricValue::Finite((origin - ms(authored_ms)) as f64),
                )),
                "native offset retains raw source-capture minus authored schedule, never transport delay: {record:?}"
            );
            assert_eq!(
                row["simulation_timing"]["authored_schedule_ns"],
                ms(authored_ms)
            );
            assert_eq!(row["simulation_timing"]["authored_schedule_at_ns"], origin);
            assert_eq!(row["simulation_timing"]["credit_issued_at_ns"], origin);
            assert_eq!(row["simulation_timing"]["schedule_to_transport_ns"], delay);
            assert_eq!(row["simulation_timing"]["ready_to_transport_ns"], delay);
        }
    }
}

#[test]
fn zero_delay_host_withdraws_a_queued_child_without_a_future_start_callback() {
    use std::{
        cell::RefCell,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    let source = simple_source(2, 1, 2, 1, None);
    let child_starts = Arc::new(AtomicUsize::new(0));
    let seen = child_starts.clone();
    let mut work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::once(move |_, executor| {
            Box::pin(async move {
                let mut source = source(0);
                let parent_session = source.next(None).map_err(crate::hosted::corpus::native)?;
                let child_session = source.next(None).map_err(crate::hosted::corpus::native)?;
                let mut parent = parent_session
                    .build_first_turn(None, Default::default())
                    .map_err(crate::hosted::corpus::native)?;
                let child = child_session
                    .build_first_turn(None, Default::default())
                    .map_err(crate::hosted::corpus::native)?;
                parent.cancel_after_ns = Some(0);
                let parent_id = RequestId::from_uuid_bytes(*parent.uuid.as_bytes());
                let child_id = RequestId::from_uuid_bytes(*child.uuid.as_bytes());
                for id in [parent_id, child_id] {
                    executor.state.borrow_mut().issued_scopes.insert(
                        id,
                        crate::hosted::executor::IssuedScope {
                            issued_ns: 0,
                            has_credit_timestamp: true,
                            worker_drop_ns: None,
                            authored_schedule_ns: None,
                            authored_schedule_at_ns: None,
                            in_results: true,
                            collect_adaptive: false,
                            scheduled_phase: Some(record_phase(
                                aiperf_core::model::metrics::Phase::Profiling,
                                "profiling",
                                0,
                                Some(0),
                            )),
                        },
                    );
                }
                let child_cancellation = tokio_util::sync::CancellationToken::new();
                let child_cancel = child_cancellation.clone();
                let child = RefCell::new(Some(child));
                let child_task = RefCell::new(None);
                let on_parent_start = |_| {
                    let child = child
                        .borrow_mut()
                        .take()
                        .expect("one parent start callback");
                    let executor = executor.clone();
                    let cancel = child_cancel.clone();
                    let starts = seen.clone();
                    *child_task.borrow_mut() = Some(tokio::task::spawn_local(async move {
                        let on_start = |_| {
                            starts.fetch_add(1, Ordering::SeqCst);
                        };
                        executor
                            .execute_scheduled_turn(child, &|_| {}, Some(&on_start), cancel)
                            .await
                    }));
                };
                let outcome = executor
                    .execute_scheduled_turn(
                        parent,
                        &|_| {},
                        Some(&on_parent_start),
                        Default::default(),
                    )
                    .await
                    .map_err(crate::hosted::corpus::native)?
                    .expect("started parent attempt");
                assert_eq!(
                    outcome.settlement.terminal,
                    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed
                );
                // Parent's send+0 cancellation settles before this child's host
                // transport round; the host must withdraw it, never start it.
                child_cancellation.cancel();
                let task = child_task
                    .borrow_mut()
                    .take()
                    .expect("parent callback spawned child");
                let result = task
                    .await
                    .map_err(crate::hosted::corpus::native)?
                    .map_err(crate::hosted::corpus::native)?;
                assert!(result.is_none());
                let state = executor.state.borrow();
                assert!(
                    state.records[&child_id].crossed_seam,
                    "the child was queued in host custody, not locally withdrawn"
                );
                assert!(state.records[&child_id].withdrawn);
                Ok(())
            })
        }),
        disclosure(),
    );
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut work);
    assert!(output.submits.is_empty());
    assert!(output.cancels.is_empty());
    assert!(work.is_finished());
    assert_eq!(child_starts.load(Ordering::SeqCst), 0);
    let report = work
        .finish(LedgerDigestBuilder::new().finish(), evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_eq!(report.ledger().submitted, 2);
    assert_eq!(report.ledger().withdrawn, 1);
    assert_eq!(report.ledger().client_only, 1);
    assert_eq!(report.ledger().engine_arrived, 0);
}
