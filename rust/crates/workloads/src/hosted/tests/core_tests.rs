// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive-reactor conformance using a scripted engine, never AISim.

use super::scripted_engine::zero_delay_host;
use crate::hosted::executor::EmbedExecutor;
use crate::hosted::reactor::BodyFactory;
use crate::hosted::*;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use std::{collections::BTreeMap, future::Future, pin::Pin, rc::Rc, sync::Arc, task::Poll};

fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}
fn id(n: u8) -> RequestId {
    RequestId::from_uuid_bytes([n; 16])
}
fn disclosure() -> HostDisclosure {
    HostDisclosure {
        label: "scripted engine".into(),
        facts: BTreeMap::new(),
    }
}
fn evidence() -> EngineEvidence {
    EngineEvidence {
        format: "test".into(),
        body: serde_json::json!({"opaque": true}),
    }
}
fn request(n: u8) -> SubmitRequest {
    SubmitRequest {
        ready_at: SimInstant::from_nanos(0),
        id: id(n),
        model: ModelKey::new_for_test("model"),
        prompt: PromptProgram {
            ids: Arc::from([11, 12]),
            provenance: PromptProvenance {
                identity: PromptIdentity::Authored,
                authored_prefix_tokens: 2,
                source: PromptSource::Synthetic { seed: 1 },
            },
        },
        max_output_tokens: 1,
        is_prewarm: false,
        output_plan: None,
        media: Arc::from([]),
        session: None,
        cache_salt: None,
        hints: RequestHints::default(),
    }
}
fn hosted(
    f: impl FnOnce(
        Rc<SimClock>,
        Rc<EmbedExecutor>,
    ) -> Pin<Box<dyn Future<Output = Result<(), EmbedError>>>>
    + Send
    + 'static,
) -> HostedWorkload {
    HostedWorkload::scripted(BodyFactory::once(f), disclosure())
}
fn one_request() -> HostedWorkload {
    hosted(|_, executor| {
        Box::pin(async move {
            executor.execute(request(1)).await?;
            Ok(())
        })
    })
}
fn step(
    work: &mut HostedWorkload,
    now: i64,
    observations: &[Observation],
) -> Result<StepOutput, EmbedError> {
    work.step(StepInput {
        now: instant(now),
        observations,
        halt: None,
    })
}
fn success(work: HostedWorkload, digest: EngineLedgerDigest) -> WorkloadReport {
    match work.finish(digest, evidence()) {
        Ok(report) => report,
        Err(failed) => panic!("unexpected failure: {:?}", failed.cause),
    }
}

#[test]
fn report_completion_failure_retains_cause_in_public_error_and_failed_artifacts() {
    use aiperf_core::request_execution::dispatch::{
        IngestDemand, MeasuredContext, OperationControlPolicy, ReportDemand, RequestReportError,
    };
    use std::error::Error;
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            executor
                .execute_request(
                    request(1),
                    MeasuredContext {
                        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        arrival_ns: 0,
                        input_length: 2,
                        requested_output_length: 1,
                        metadata: Default::default(),
                        report: ReportDemand {
                            ingest: IngestDemand::Consume,
                            raw_exchange: true,
                            response_capture: false,
                        },
                        control_policy: OperationControlPolicy {
                            context_overflow_substrings: Arc::from([]),
                            classify_context_overflow:
                                aiperf_workloads::agentx::scenario::is_context_overflow_response,
                        },
                    },
                )
                .await?;
            Ok(())
        })
    });
    let mut engine = FakeEngine::default();
    let batch = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    engine.apply_zero_delay_host(0, batch, &mut work);
    let observations = engine.complete(1);
    let error = step(&mut work, 1, &observations)
        .err()
        .expect("missing requested exchange must fail report completion");
    assert!(matches!(error, EmbedError::Execution(_)));
    let report = error.source().unwrap();
    assert_eq!(report.to_string(), "native report completion");
    assert!(matches!(
        report
            .source()
            .unwrap()
            .downcast_ref::<RequestReportError>(),
        Some(RequestReportError::MissingRequestedExchange)
    ));
    assert!(!work.is_finished());
    let failed = work
        .finish(engine.ledger.finish(), evidence())
        .err()
        .unwrap();
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("failed-report");
    failed.report.write_artifacts(&dir).unwrap();
    for name in ["failed-report.json", "failed-report.txt"] {
        let raw = std::fs::read_to_string(dir.join(name)).unwrap();
        assert!(raw.contains("native report completion"), "{raw}");
        assert!(
            raw.contains("request report missing requested exchange"),
            "{raw}"
        );
    }
}

#[test]
fn abort_diagnostic_controls_cannot_forge_failed_artifact_lines() {
    let diagnostic =
        "operator\nVERDICT: Ok\rhidden\tfield\0\u{1b}[2J\u{85}\u{2028}\u{2029}\u{202e}雪";
    let root = tempfile::tempdir().unwrap();
    for participant in [false, true] {
        let (cause, prefix) = if participant {
            (
                AbortCause::Participant(diagnostic.into()),
                "participant failure",
            )
        } else {
            (AbortCause::Host(diagnostic.into()), "host abort")
        };
        let failed = one_request().abort(cause, Some(evidence()));
        let dir = root
            .path()
            .join(if participant { "participant" } else { "host" });
        failed.report.write_artifacts(&dir).unwrap();
        let text = std::fs::read_to_string(dir.join("failed-report.txt")).unwrap();
        let reason = text
            .lines()
            .find(|line| line.starts_with("FAILED: "))
            .unwrap();
        assert!(reason.starts_with(&format!("FAILED: {prefix}: operator\\nVERDICT: Ok\\r")));
        assert!(reason.contains("\\u{1b}[2J"));
        assert!(!text.contains("\nVERDICT: Ok"));
        assert!(!text.chars().any(|ch| matches!(
            ch,
            '\r' | '\t' | '\0' | '\u{1b}' | '\u{85}' | '\u{2028}' | '\u{2029}' | '\u{202e}'
        )));
        assert!(text.ends_with("No valid benchmark result.\n"));
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("failed-report.json")).unwrap())
                .unwrap();
        assert_eq!(json["reason"], format!("{prefix}: {diagnostic}"));
        assert_eq!(json["verdict"], "failed");
    }
}

#[test]
fn duplicate_local_custody_is_a_participant_failure_not_engine_echo() {
    use crate::hosted::executor::LocalRequestFailure;
    for prepared in [false, true] {
        let mut work = hosted(move |_, executor| {
            Box::pin(async move {
                if prepared {
                    executor.stage(request(1))?;
                    executor.stage(request(1))?;
                } else {
                    let mut first = Box::pin(executor.execute(request(1)));
                    std::future::poll_fn(|cx| {
                        assert!(first.as_mut().poll(cx).is_pending());
                        Poll::Ready(())
                    })
                    .await;
                    executor.execute(request(1)).await?;
                }
                Ok(())
            })
        });
        let error = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .err()
            .unwrap();
        let EmbedError::Execution(source) = error else {
            panic!("local duplicate was attributed outside the participant: {error:?}");
        };
        match source.downcast_ref::<LocalRequestFailure>() {
            Some(LocalRequestFailure::DuplicatePreparedRequest(request_id)) if prepared => {
                assert_eq!(*request_id, id(1));
            }
            Some(LocalRequestFailure::DuplicateSubmission(request_id)) if !prepared => {
                assert_eq!(*request_id, id(1));
            }
            other => panic!("wrong local duplicate source: {other:?}"),
        }
        let failed = work
            .finish(LedgerDigestBuilder::new().finish(), evidence())
            .err()
            .unwrap();
        assert!(matches!(
            failed.cause,
            FailureCause::Aborted(AbortCause::Participant(_))
        ));
    }
}

#[derive(Default)]
struct FakeEngine {
    latency: i64,
    latencies: BTreeMap<RequestId, i64>,
    drop_cancels: bool,
    reverse_facts: bool,
    duplicate_terminal: bool,
    unknown_id: bool,
    live: BTreeMap<RequestId, (i64, u32)>,
    ledger: LedgerDigestBuilder,
    applied: Vec<(&'static str, RequestId)>,
}
impl FakeEngine {
    fn apply_zero_delay_host(
        &mut self,
        now: i64,
        output: StepOutput,
        work: &mut HostedWorkload,
    ) -> Vec<Observation> {
        let output = zero_delay_host(output, work);
        let mut facts = Vec::new();
        for id in output.cancels {
            self.applied.push(("cancel", id));
            if !self.drop_cancels
                && let Some((arrival, input)) = self.live.remove(&id)
            {
                facts.push(self.terminal(id, now, arrival, input, TerminalStatus::Canceled));
            }
        }
        for submit in output.submits {
            self.applied.push(("submit", submit.id));
            assert!(
                self.live
                    .insert(submit.id, (now, submit.prompt.ids.len() as u32))
                    .is_none()
            );
        }
        facts
    }
    fn complete(&mut self, now: i64) -> Vec<Observation> {
        let ready: Vec<_> = self
            .live
            .iter()
            .filter(|(id, (at, _))| {
                *at + self.latencies.get(id).copied().unwrap_or(self.latency) <= now
            })
            .map(|(id, data)| (*id, *data))
            .collect();
        let mut facts = Vec::new();
        for (id, (arrival, input)) in ready {
            self.live.remove(&id);
            facts.push(Observation::Admitted {
                id,
                at: instant(arrival),
                reused_tokens: 0,
            });
            facts.push(Observation::Token {
                id,
                at: instant(now),
                token_id: 7,
            });
            let terminal = self.terminal(id, now, arrival, input, TerminalStatus::Completed);
            facts.push(terminal.clone());
            if self.duplicate_terminal {
                facts.push(terminal);
            }
        }
        if self.reverse_facts {
            facts.reverse();
        }
        if self.unknown_id {
            facts.push(Observation::Token {
                id: id(99),
                at: instant(now),
                token_id: 9,
            });
        }
        facts
    }
    fn terminal(
        &mut self,
        id: RequestId,
        now: i64,
        arrival: i64,
        input_tokens: u32,
        status: TerminalStatus,
    ) -> Observation {
        self.ledger
            .record(
                id,
                status,
                instant(now),
                u32::from(status == TerminalStatus::Completed),
            )
            .unwrap();
        Observation::Terminal {
            id,
            at: instant(now),
            status,
            echo: TerminalEcho {
                arrival: instant(arrival),
                input_tokens,
            },
            usage: Usage::default(),
            cause: None,
        }
    }
}

#[test]
fn fake_engine_runs_per_request_latency_script() {
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            let (first, second) =
                tokio::join!(executor.execute(request(1)), executor.execute(request(2)));
            first?;
            second?;
            Ok(())
        })
    });
    let mut engine = FakeEngine {
        latencies: BTreeMap::from([(id(1), 10), (id(2), 5)]),
        ..Default::default()
    };
    engine.apply_zero_delay_host(
        0,
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = engine.complete(5);
    assert!(matches!(facts.last(), Some(Observation::Terminal { id: done, .. }) if *done == id(2)));
    step(&mut work, 5, &facts).unwrap();
    assert!(!work.is_finished());
    let facts = engine.complete(10);
    step(&mut work, 10, &facts).unwrap();
    assert_eq!(
        success(work, engine.ledger.finish()).ledger().by_status,
        [2, 0, 0, 0]
    );
}

#[test]
fn origin_shift_preserves_relative_metrics_and_shifts_absolute_ledger() {
    fn run(origin: i64) -> serde_json::Value {
        let mut work = hosted(|clock, executor| {
            Box::pin(async move {
                clock.clone().sleep(10).await;
                executor.execute(request(1)).await?;
                Ok(())
            })
        });
        let mut engine = FakeEngine {
            latency: 5,
            ..Default::default()
        };
        let output = work
            .start(
                instant(origin),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        assert!(output.submits.is_empty());
        assert_eq!(output.next_wakeup, Some(instant(origin + 10)));
        assert_eq!(work.next_wakeup().unwrap(), output.next_wakeup);
        assert!(
            engine
                .apply_zero_delay_host(origin, output, &mut work)
                .is_empty()
        );
        let output = step(&mut work, origin + 10, &[]).unwrap();
        engine.apply_zero_delay_host(origin + 10, output, &mut work);
        let facts = engine.complete(origin + 15);
        step(&mut work, origin + 15, &facts).unwrap();
        assert!(work.is_finished());
        let report = success(work, engine.ledger.finish());
        assert!(report.render_text().starts_with("SIMULATED"));
        assert!(report.render_text().contains("scripted engine"));
        report.to_json()
    }
    let first = run(0);
    let shifted = run(1_000_000_000_000);
    assert_eq!(
        first["records"][0]["metrics"], shifted["records"][0]["metrics"],
        "native relative metrics must be origin invariant"
    );
    assert_eq!(
        first["records"][0]["simulation_timing"]["ready_to_terminal_ns"],
        shifted["records"][0]["simulation_timing"]["ready_to_terminal_ns"]
    );
    assert_eq!(
        first["records"][0]["simulation_timing"]["ready_to_terminal_ns"],
        5
    );
    for field in [
        "ready_at_ns",
        "transport_started_at_ns",
        "request_sent_at_ns",
        "engine_arrived_at_ns",
    ] {
        assert_eq!(
            shifted["records"][0]["simulation_timing"][field]
                .as_i64()
                .unwrap()
                - first["records"][0]["simulation_timing"][field]
                    .as_i64()
                    .unwrap(),
            1_000_000_000_000
        );
    }
    for field in ["end_ns", "first_token_ns"] {
        assert_eq!(
            shifted["records"][0][field].as_i64().unwrap()
                - first["records"][0][field].as_i64().unwrap(),
            1_000_000_000_000
        );
    }
}

#[test]
fn cancel_ignoring_engine_never_closes_a_dropped_future() {
    let mut work = hosted(|clock, executor| {
        Box::pin(async move {
            let mut request = Box::pin(executor.execute(request(1)));
            std::future::poll_fn(|cx| {
                assert!(request.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            clock.clone().sleep(10).await;
            drop(request);
            Ok(())
        })
    });
    let mut engine = FakeEngine {
        drop_cancels: true,
        latency: 100,
        ..Default::default()
    };
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert_eq!(output.submits.len(), 1);
    engine.apply_zero_delay_host(0, output, &mut work);
    let output = step(&mut work, 10, &[]).unwrap();
    assert_eq!(output.cancels, [id(1)]);
    engine.apply_zero_delay_host(10, output, &mut work);
    assert!(!work.is_finished());
    let failed = match work.finish(engine.ledger.finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("cancel intent is not terminal authority"),
    };
    assert!(matches!(failed.cause, FailureCause::Unfinished { live: 1 }));
    assert!(failed.report.render_text().contains("FAILED"));
    // Engine evidence is published as its own artifact; the benchmark report
    // must not carry it, so nothing produced by the engine is printed as a
    // measurement.
    assert!(
        failed
            .report
            .to_json()
            .get("Engine evidence (not benchmark)")
            .is_none(),
        "the failed report must not embed engine evidence"
    );
}

#[test]
fn timer_wins_completion_tie_and_batches_cancel_before_submit() {
    let mut work = hosted(|clock, executor| {
        Box::pin(async move {
            let mut first = Box::pin(executor.execute(request(1)));
            std::future::poll_fn(|cx| {
                assert!(first.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            clock.clone().sleep(10).await;
            drop(first);
            executor.execute(request(2)).await?;
            Ok(())
        })
    });
    let mut engine = FakeEngine {
        latency: 10,
        ..Default::default()
    };
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert_eq!(output.next_wakeup, Some(instant(10)));
    assert_eq!(work.next_wakeup().unwrap(), Some(instant(10)));
    engine.apply_zero_delay_host(0, output, &mut work);
    // Host selects the timer first; physical completions at 10 have not run yet.
    let output = step(&mut work, 10, &[]).unwrap();
    assert_eq!(output.cancels, [id(1)]);
    assert_eq!(
        output.submits.iter().map(|s| s.id).collect::<Vec<_>>(),
        [id(2)]
    );
    let facts = engine.apply_zero_delay_host(10, output, &mut work);
    assert_eq!(
        &engine.applied[1..],
        &[("cancel", id(1)), ("submit", id(2))]
    );
    step(&mut work, 10, &facts).unwrap();
    assert!(engine.complete(10).is_empty());
    let facts = engine.complete(20);
    step(&mut work, 20, &facts).unwrap();
    let report = success(work, engine.ledger.finish());
    assert_eq!(report.ledger().by_status, [1, 0, 1, 0]);
    assert!(report.render_text().contains("deadline"));
}

#[test]
fn same_batch_submit_cancel_is_withdrawn_and_ledger_is_complete() {
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            let mut future = Box::pin(executor.execute(request(1)));
            std::future::poll_fn(|cx| {
                assert!(future.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            drop(future);
            executor.execute(request(2)).await?;
            Ok(())
        })
    });
    let mut engine = FakeEngine {
        latency: 5,
        ..Default::default()
    };
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert!(output.cancels.is_empty());
    assert_eq!(
        output.submits.iter().map(|s| s.id).collect::<Vec<_>>(),
        [id(2)]
    );
    engine.apply_zero_delay_host(0, output, &mut work);
    let facts = engine.complete(5);
    step(&mut work, 5, &facts).unwrap();
    let report = success(work, engine.ledger.finish());
    assert_eq!(report.ledger().submitted, 2);
    assert_eq!(report.ledger().withdrawn, 1);
    assert_eq!(report.ledger().by_status, [1, 0, 0, 0]);
    let json = report.to_json();
    assert_eq!(json["records"].as_array().unwrap().len(), 2);
    assert_eq!(json["records"][0]["outcome"], "Withdrawn");
    assert_eq!(json["records"][1]["outcome"], "Completed");
}

#[test]
fn regression_is_explicit_and_poisons_finish() {
    let mut work = one_request();
    zero_delay_host(
        work.start(
            instant(10),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    assert!(
        matches!(step(&mut work, 9, &[]), Err(EmbedError::Contract(ContractViolation::TimeRegressed { from, to })) if from == instant(10) && to == instant(9))
    );
    assert!(matches!(
        step(&mut work, 11, &[]),
        Err(EmbedError::Contract(ContractViolation::Poisoned))
    ));
    assert!(!work.is_finished());
    let failed = match work.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("a time regression must not finish successfully"),
    };
    assert!(matches!(failed.cause,
        FailureCause::Aborted(AbortCause::Contract(ContractViolation::TimeRegressed { from, to }))
        if from == instant(10) && to == instant(9)
    ));
}

#[test]
fn fake_engine_faults_poison_without_a_success_report() {
    for (reverse_facts, duplicate_terminal, unknown_id) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut engine = FakeEngine {
            latency: 5,
            reverse_facts,
            duplicate_terminal,
            unknown_id,
            ..Default::default()
        };
        let mut work = one_request();
        engine.apply_zero_delay_host(
            0,
            work.start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        let facts = engine.complete(5);
        let err = step(&mut work, 5, &facts)
            .err()
            .expect("bad facts must fail");
        match err {
            EmbedError::Contract(ContractViolation::AfterTerminal(_)) if reverse_facts => {}
            EmbedError::Contract(ContractViolation::DuplicateTerminal(_)) if duplicate_terminal => {
            }
            EmbedError::Contract(ContractViolation::UnknownRequest(_)) if unknown_id => {}
            other => panic!("wrong fault: {other:?}"),
        }
        let failed = match work.finish(engine.ledger.finish(), evidence()) {
            Err(failed) => failed,
            Ok(_) => panic!("poison cannot become success"),
        };
        assert!(
            failed
                .report
                .render_text()
                .contains("No valid benchmark result")
        );
    }
}

#[test]
fn digest_mismatch_and_missing_terminal_cannot_publish_success() {
    let mut engine = FakeEngine {
        latency: 5,
        ..Default::default()
    };
    let mut work = one_request();
    engine.apply_zero_delay_host(
        0,
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = engine.complete(5);
    step(&mut work, 5, &facts).unwrap();
    let failed = match work.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("missing independent record must fail"),
    };
    assert!(matches!(failed.cause, FailureCause::LedgerMismatch(_)));
    assert!(failed.report.render_text().contains("ledger mismatch"));
}

#[test]
fn halt_cancels_equal_deadline_ids_in_registration_not_uuid_order() {
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            let (a, b) = tokio::join!(executor.execute(request(2)), executor.execute(request(1)));
            a?;
            b?;
            Ok(())
        })
    });
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut work);
    assert_eq!(
        output.submits.iter().map(|s| s.id).collect::<Vec<_>>(),
        [id(2), id(1)]
    );
    let output = work
        .step(StepInput {
            now: instant(10),
            observations: &[],
            halt: Some(HaltCause::Host("stop".into())),
        })
        .unwrap();
    assert_eq!(output.cancels, [id(2), id(1)]);
}

#[test]
fn halt_cancels_live_ids_and_waits_for_engine_acknowledgement() {
    let mut work = one_request();
    let mut engine = FakeEngine::default();
    engine.apply_zero_delay_host(
        20,
        work.start(
            instant(20),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let output = work
        .step(StepInput {
            now: instant(25),
            observations: &[],
            halt: Some(HaltCause::VirtualTimeLimit { limit: instant(25) }),
        })
        .unwrap();
    assert_eq!(output.cancels, [id(1)]);
    assert!(output.submits.is_empty());
    assert!(!work.is_finished());
    let facts = engine.apply_zero_delay_host(25, output, &mut work);
    step(&mut work, 25, &facts).unwrap();
    assert_eq!(
        success(work, engine.ledger.finish()).verdict(),
        RunVerdict::Truncated
    );
}

#[test]
fn self_waking_body_fails_the_park_watchdog() {
    let mut work = hosted(|_, _| {
        Box::pin(async {
            loop {
                tokio::task::yield_now().await;
            }
        })
    });
    assert!(matches!(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        ),
        Err(EmbedError::Contract(ContractViolation::ClockStarved(_)))
    ));
}

#[test]
fn control_policy_disagreement_surfaces_typed_cause_without_settlement() {
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            let policy = aiperf_core::request_execution::dispatch::OperationControlPolicy {
                context_overflow_substrings: Arc::from([]),
                classify_context_overflow: |_, _| false,
            };
            executor.execute_with_policy(request(1), policy).await?;
            Ok(())
        })
    });
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = [Observation::Terminal {
        id: id(1),
        at: instant(5),
        status: TerminalStatus::Rejected,
        echo: TerminalEcho {
            arrival: instant(0),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: Some(RejectionCause::ContextOverflow),
    }];
    assert!(
        matches!(step(&mut work, 5, &facts), Err(EmbedError::Contract(ContractViolation::ControlPolicyDisagreement { id: bad, typed: true, policy: false })) if bad == id(1))
    );
    let failed = match work.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("policy mismatch must never finish"),
    };
    assert!(matches!(
        failed.cause,
        FailureCause::Aborted(AbortCause::Contract(
            ContractViolation::ControlPolicyDisagreement { .. }
        ))
    ));
    assert!(
        failed
            .report
            .render_text()
            .contains("control policy disagreement")
    );
}

fn native_turn() -> aiperf_core::request_execution::dispatch::PreparedTurn {
    use aiperf_core::model::exchange::credit::{PreparedEndpointReference, TurnDataPolicy};
    use aiperf_core::request_execution::dispatch::{
        PreparedEndpointBinding, PreparedTurn, Request,
    };
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "session".into(),
        responses_continuation_keys: None,
        request: Request {
            uuid: uuid::Uuid::from_bytes(id(1).as_uuid_bytes()),
            input_length: 2,
            max_output_tokens: 1,
            prompt_text: None,
            body: None,
            headers: Default::default(),
            parameters: Default::default(),
            endpoint_path: None,
            streaming: false,
            x_correlation_id: None,
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "model".into(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
            endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
        }),
        endpoint_aware: false,
        allows_response_chaining: false,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}
fn native_context() -> aiperf_core::request_execution::dispatch::MeasuredContext {
    use aiperf_core::request_execution::dispatch::*;
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 2,
        requested_output_length: 1,
        metadata: aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
            use_server_token_count: Some(false),
            ..Default::default()
        },
        report: ReportDemand {
            ingest: IngestDemand::Consume,
            raw_exchange: false,
            response_capture: false,
        },
        control_policy: OperationControlPolicy {
            context_overflow_substrings: Arc::from(["maximum context length".into()]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    }
}

fn assert_local_withdrawal(error: &anyhow::Error, request_id: RequestId) {
    let Some(EmbedError::Execution(source)) = error.downcast_ref::<EmbedError>() else {
        panic!("withdrawal lost its local execution error: {error:?}");
    };
    assert!(matches!(
        source.downcast_ref::<crate::hosted::executor::LocalRequestFailure>(),
        Some(crate::hosted::executor::LocalRequestFailure::Withdrawn(id)) if *id == request_id
    ));
}

#[test]
fn native_callback_is_ttft_for_late_arrivals_and_both_wakeup_paths() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    for origin in [-100, 100] {
        for split_terminal in [false, true] {
            let mut work = hosted(|clock, executor| {
                Box::pin(async move {
                    clock.sleep(20).await;
                    executor.stage(request(1))?;
                    let calls = std::cell::Cell::new(0);
                    let outcome = executor
                        .execute_measured(native_turn(), native_context(), &|ttft_ns| {
                            assert_eq!(ttft_ns, 5);
                            calls.set(calls.get() + 1);
                        })
                        .await
                        .map_err(|error| EmbedError::Execution(error.into()))?;
                    assert_eq!(calls.get(), 1);
                    let result = outcome.result.unwrap();
                    assert_eq!(result.outcome.end_ns - result.outcome.start_ns, 5);
                    Ok(())
                })
            });
            let mut engine = FakeEngine {
                latency: 5,
                ..Default::default()
            };
            let first = work
                .start(
                    instant(origin),
                    aiperf_results::metrics::native_report_observer_factory(),
                    aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
                )
                .unwrap();
            assert_eq!(first.next_wakeup, Some(instant(origin + 20)));
            assert!(first.submits.is_empty());
            let submit = step(&mut work, origin + 20, &[]).unwrap();
            engine.apply_zero_delay_host(origin + 20, submit, &mut work);
            let facts = engine.complete(origin + 25);
            if split_terminal {
                step(&mut work, origin + 25, &facts[..2]).unwrap();
                assert!(!work.is_finished());
                step(&mut work, origin + 25, &facts[2..]).unwrap();
            } else {
                step(&mut work, origin + 25, &facts).unwrap();
            }
            let json = success(work, engine.ledger.finish()).to_json();
            let row = &json["records"][0];
            assert_eq!(row["simulation_timing"]["ready_at_ns"], origin + 20);
            assert_eq!(row["first_token_ns"], origin + 25);
            assert_eq!(row["end_ns"], origin + 25);
        }
    }
}

#[test]
fn classified_withdrawal_is_none_without_an_engine_terminal_or_error_label() {
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            let mut execution =
                Box::pin(executor.execute_request_classified(request(1), native_context(), true));
            std::future::poll_fn(|cx| {
                assert!(execution.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            executor.state.borrow_mut().halt(
                HaltCause::Host("withdraw before publication".into()),
                instant(100),
            );
            assert!(execution.await?.is_none());
            let state = executor.state.borrow();
            assert!(state.records[&id(1)].withdrawn);
            assert!(state.records[&id(1)].terminal.is_none());
            Ok(())
        })
    });
    let batch = work
        .start(
            instant(100),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let batch = zero_delay_host(batch, &mut work);
    assert!(batch.submits.is_empty());
    assert!(batch.cancels.is_empty());
    assert!(work.is_finished());
    let report = success(work, LedgerDigestBuilder::new().finish());
    assert_eq!(report.ledger().withdrawn, 1);
    assert_eq!(report.ledger().by_status, [0; 4]);
}

#[test]
fn native_binding_delivers_first_token_even_with_terminal_in_same_batch() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            executor.stage(request(1))?;
            let first = std::cell::Cell::new(None);
            let outcome = executor
                .execute_measured(native_turn(), native_context(), &|at| first.set(Some(at)))
                .await
                .map_err(|err| EmbedError::Lowering(err.into()))?;
            assert_eq!(first.get(), Some(5));
            assert_eq!(outcome.settlement.at_ns, 5);
            let result = outcome.result.unwrap();
            assert_eq!(
                result.outcome.model_response.output_token_ids,
                Some(vec![7])
            );
            assert_eq!(result.outcome.start_ns, 100);
            assert_eq!(result.outcome.end_ns, 105);
            Ok(())
        })
    });
    let mut engine = FakeEngine {
        latency: 5,
        ..Default::default()
    };
    engine.apply_zero_delay_host(
        100,
        work.start(
            instant(100),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = engine.complete(105);
    step(&mut work, 105, &facts).unwrap();
    success(work, engine.ledger.finish());
}

#[test]
fn native_precanceled_submission_is_withdrawn_not_a_terminal() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            executor.stage(request(1))?;
            let cancellation = tokio_util::sync::CancellationToken::new();
            cancellation.cancel();
            let error = executor
                .execute_measured_cancellable(
                    native_turn(),
                    native_context(),
                    &|_| {},
                    cancellation,
                )
                .await
                .expect_err("withdrawn work has no engine terminal to return");
            assert_local_withdrawal(&error, id(1));
            Ok(())
        })
    });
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
    assert!(
        work.is_finished(),
        "withdrawal must retire its waiter before the final park"
    );
    let report = success(work, LedgerDigestBuilder::new().finish());
    assert_eq!(report.ledger().withdrawn, 1);
    assert_eq!(report.ledger().by_status, [0; 4]);
}

#[test]
fn same_batch_withdrawal_parks_successor_timer_before_returning() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    for zero_deadline in [false, true] {
        let mut work = hosted(move |clock, executor| {
            Box::pin(async move {
                executor.stage(request(1))?;
                let cancellation = tokio_util::sync::CancellationToken::new();
                let mut turn = native_turn();
                if zero_deadline {
                    turn.request.cancel_after_ns = Some(0);
                } else {
                    cancellation.cancel();
                }
                let result = executor
                    .execute_measured_cancellable(turn, native_context(), &|_| {}, cancellation)
                    .await;
                if zero_deadline {
                    let outcome = result.map_err(|error| EmbedError::Execution(error.into()))?;
                    assert_eq!(
                        outcome.settlement.terminal,
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed
                    );
                } else {
                    assert_local_withdrawal(
                        &result.expect_err("withdrawal has no transport attempt"),
                        id(1),
                    );
                }
                clock.sleep(10).await;
                Ok(())
            })
        });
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
        assert_eq!(
            output.next_wakeup,
            Some(instant(10)),
            "the host needs the successor timer after withdrawal"
        );
        assert_eq!(work.next_wakeup().unwrap(), output.next_wakeup);
        assert!(!work.is_finished());
        // The only subsequent call is at the timer the participant advertised.
        step(&mut work, output.next_wakeup.unwrap().as_nanos(), &[]).unwrap();
        assert!(work.is_finished());
        let report = success(work, LedgerDigestBuilder::new().finish());
        assert_eq!(report.ledger().withdrawn, u64::from(!zero_deadline));
        assert_eq!(report.ledger().client_only, u64::from(zero_deadline));
        assert_eq!(report.ledger().by_status, [0; 4]);
    }
}

#[test]
fn sequential_withdrawals_retire_without_host_pokes() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            for number in [1, 2, 3] {
                executor.stage(request(number))?;
                let mut turn = native_turn();
                turn.request.uuid = uuid::Uuid::from_bytes(id(number).as_uuid_bytes());
                let cancellation = tokio_util::sync::CancellationToken::new();
                cancellation.cancel();
                let error = executor
                    .execute_measured_cancellable(turn, native_context(), &|_| {}, cancellation)
                    .await
                    .expect_err("withdrawal has no engine terminal");
                assert_local_withdrawal(&error, id(number));
            }
            Ok(())
        })
    });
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
    assert!(output.next_wakeup.is_none());
    assert!(work.is_finished());
    assert_eq!(
        success(work, LedgerDigestBuilder::new().finish())
            .ledger()
            .withdrawn,
        3
    );
}

#[test]
fn failures_are_attributed_to_the_responsible_side() {
    fn assert_participant(failed: FailedRun, diagnostic: &str) {
        assert!(
            matches!(&failed.cause,
                FailureCause::Aborted(AbortCause::Participant(reason)) if reason.contains(diagnostic)
            ),
            "wrong origin: {:?}",
            failed.cause
        );
        let text = failed.report.render_text();
        assert!(
            text.contains("participant failure:") && text.contains(diagnostic),
            "{text}"
        );
        assert!(!text.contains("host abort:"), "{text}");
        assert!(
            failed.report.to_json()["reason"]
                .as_str()
                .unwrap()
                .starts_with("participant failure:")
        );
    }

    // A future-stamped scrape is the host's contract breach, not an AIPerf
    // lowering defect. The first cause must survive poisoning and finish.
    let mut out_of_run = one_request();
    zero_delay_host(
        out_of_run
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
        &mut out_of_run,
    );
    let facts = [Observation::EngineMetrics {
        at: instant(2),
        families: Vec::new(),
    }];
    assert!(step(&mut out_of_run, 1, &facts).is_err());
    let failed = match out_of_run.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("a rejected observation cannot finish as success"),
    };
    assert!(matches!(
        failed.cause,
        FailureCause::Aborted(AbortCause::Contract(
            ContractViolation::MetricsTimestampOutsideRun { at, origin, now }
        )) if at == instant(2) && origin == instant(0) && now == instant(1)
    ));
    let text = failed.report.render_text();
    assert!(
        text.contains("contract violation: engine metrics timestamp"),
        "{text}"
    );
    assert!(!text.contains("participant failure:"), "{text}");
    assert!(
        failed.report.to_json()["reason"]
            .as_str()
            .unwrap()
            .starts_with("contract violation:")
    );

    let mut lowering = hosted(|_, _| {
        Box::pin(async {
            Err(EmbedError::Lowering(
                std::io::Error::other("participant lowering failed").into(),
            ))
        })
    });
    assert!(
        lowering
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .is_err()
    );
    let failed = match lowering.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("body failure cannot finish"),
    };
    assert_participant(failed, "lowering: participant lowering failed");

    let abandoned = one_request().abort(AbortCause::Host("operator stop".into()), Some(evidence()));
    assert!(
        matches!(&abandoned.cause, FailureCause::Aborted(AbortCause::Host(reason)) if reason == "operator stop")
    );
    assert!(
        abandoned
            .report
            .render_text()
            .contains("host abort: operator stop")
    );
    assert!(
        !abandoned
            .report
            .render_text()
            .contains("participant failure:")
    );
}

#[test]
fn host_metrics_timestamps_outside_run_are_attributed_at_ingestion() {
    for at in [4, 7] {
        let mut work = one_request();
        zero_delay_host(
            work.start(
                instant(5),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        let facts = [Observation::EngineMetrics {
            at: instant(at),
            families: Vec::new(),
        }];
        assert!(matches!(
            step(&mut work, 6, &facts),
            Err(EmbedError::Contract(ContractViolation::MetricsTimestampOutsideRun {
                at: actual, origin, now
            })) if actual == instant(at) && origin == instant(5) && now == instant(6)
        ));
        assert!(matches!(
            step(&mut work, 6, &[]),
            Err(EmbedError::Contract(ContractViolation::Poisoned))
        ));
        let failed = match work.finish(LedgerDigestBuilder::new().finish(), evidence()) {
            Err(failed) => failed,
            Ok(_) => panic!("invalid host timestamp cannot finish successfully"),
        };
        assert!(matches!(
            failed.cause,
            FailureCause::Aborted(AbortCause::Contract(
                ContractViolation::MetricsTimestampOutsideRun { at: actual, origin, now }
            )) if actual == instant(at) && origin == instant(5) && now == instant(6)
        ));
        assert!(failed.report.render_text().contains("contract violation:"));
        assert!(!failed.report.render_text().contains("participant failure:"));
        assert!(
            failed
                .report
                .render_text()
                .contains("outside the started run")
        );
    }
}

#[test]
fn host_metrics_accept_exact_origin_and_current_instant() {
    for at in [5, 6] {
        let mut work = one_request();
        zero_delay_host(
            work.start(
                instant(5),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        step(
            &mut work,
            6,
            &[Observation::EngineMetrics {
                at: instant(at),
                families: Vec::new(),
            }],
        )
        .unwrap();
    }
}

#[test]
fn non_contract_step_failures_keep_their_diagnostics_at_finish() {
    let mut work = hosted(|clock, _| {
        Box::pin(async move {
            clock.sleep(1).await;
            Err(EmbedError::Lowering(
                std::io::Error::other("participant step lowering failed").into(),
            ))
        })
    });
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    assert!(matches!(
        step(&mut work, 1, &[]),
        Err(EmbedError::Lowering(_))
    ));
    assert!(matches!(
        step(&mut work, 1, &[]),
        Err(EmbedError::Contract(ContractViolation::Poisoned))
    ));
    let failed = match work.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("a rejected observation cannot become success"),
    };
    let text = failed.report.render_text();
    assert!(text.contains("participant step lowering failed"), "{text}");
    assert!(text.contains("participant failure:"), "{text}");
    assert!(!text.contains("contract violation: poisoned"), "{text}");
}

#[test]
fn contradictory_terminal_keeps_status_and_cause_at_finish() {
    let mut work = one_request();
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = [Observation::Terminal {
        id: id(1),
        at: instant(1),
        status: TerminalStatus::Completed,
        echo: TerminalEcho {
            arrival: instant(0),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: Some(RejectionCause::ContextOverflow),
    }];
    assert!(step(&mut work, 1, &facts).is_err());
    let failed = match work.finish(LedgerDigestBuilder::new().finish(), evidence()) {
        Err(failed) => failed,
        Ok(_) => panic!("contradictory terminal cannot become success"),
    };
    let text = failed.report.render_text();
    assert!(
        text.contains("Completed") && text.contains("ContextOverflow"),
        "{text}"
    );
    assert!(
        text.contains("contract violation:"),
        "the contradiction is the engine's contract fault: {text}"
    );
    assert!(!text.contains("contract violation: poisoned"), "{text}");
}

#[test]
fn binding_implements_native_request_executor() {
    fn native<T: aiperf_core::request_execution::dispatch::RequestExecutor>() {}
    native::<EmbedExecutor>();
}

#[test]
fn hosted_rng_policy_covers_factory_and_resumed_local_children() {
    use aiperf_core::rng::{
        ConfiguredRandomGenerator, RuntimeRngBackend, configured_runtime_rng_backend,
    };
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hosted_rng_policy_covers_factory_and_resumed_local_children"
        ),
        &[("AIPERF_RNG_BACKEND", Some("rust"))],
    ) {
        return;
    }
    assert_eq!(configured_runtime_rng_backend(), RuntimeRngBackend::Rust);
    let mut work = hosted(|clock, _| {
        // Runs synchronously in Reactor::start, before the first body poll.
        assert!(matches!(
            ConfiguredRandomGenerator::from_seed_or_entropy(Some(7)),
            ConfiguredRandomGenerator::Python(_)
        ));
        Box::pin(async move {
            tokio::task::spawn_local(async move {
                clock.sleep(10).await;
                // Runs on a later step, not under start or preparation. A scope
                // around only the root future would also miss this child poll.
                assert!(matches!(
                    ConfiguredRandomGenerator::from_seed_or_entropy(Some(7)),
                    ConfiguredRandomGenerator::Python(_)
                ));
            })
            .await
            .unwrap();
            Ok(())
        })
    });
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    assert!(!work.is_finished());
    assert_eq!(configured_runtime_rng_backend(), RuntimeRngBackend::Rust);
    step(&mut work, 10, &[]).unwrap();
    assert!(work.is_finished());
    assert_eq!(configured_runtime_rng_backend(), RuntimeRngBackend::Rust);
}

#[test]
fn detached_workload_tasks_must_retire_before_finish() {
    let mut work = hosted(|clock, _| {
        Box::pin(async move {
            tokio::task::spawn_local(async move {
                clock.sleep(10).await;
            });
            Ok(())
        })
    });
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    assert!(
        !work.is_finished(),
        "parked generator tasks still belong to this workload"
    );
    step(&mut work, 10, &[]).unwrap();
    assert!(work.is_finished());
}

#[test]
fn halt_retires_parked_generators_without_later_submissions() {
    let mut work = hosted(|clock, executor| {
        Box::pin(async move {
            tokio::task::spawn_local(async move {
                clock.sleep(10).await;
                executor.execute(request(1)).await.unwrap();
            });
            Ok(())
        })
    });
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let output = work
        .step(StepInput {
            now: instant(5),
            observations: &[],
            halt: Some(HaltCause::Host("stop".into())),
        })
        .unwrap();
    assert!(output.submits.is_empty());
    assert!(
        output.next_wakeup.is_none(),
        "halt must remove parked generator timers"
    );
    assert!(work.is_finished());
}

#[test]
fn native_request_deadline_is_anchored_at_explicit_send_and_waits_for_terminal() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    for offset in [0, 7, 1_000] {
        let mut work = hosted(move |clock, executor| {
            Box::pin(async move {
                // Staging/preparation is not arrival. The request crosses the
                // seam only after this independently chosen late-arrival offset.
                executor.stage(request(1))?;
                clock.sleep(offset).await;
                let mut turn = native_turn();
                turn.request.cancel_after_ns = Some(10);
                executor
                    .execute_measured(turn, native_context(), &|_| {})
                    .await
                    .map_err(|err| EmbedError::Lowering(err.into()))?;
                Ok(())
            })
        });
        let mut engine = FakeEngine {
            latency: 10,
            ..Default::default()
        };
        let arrival = 100 + offset;
        let deadline = arrival + 10;
        let mut output = work
            .start(
                instant(100),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        if offset != 0 {
            assert!(output.submits.is_empty());
            assert_eq!(output.next_wakeup, Some(instant(arrival)));
            output = step(&mut work, arrival, &[]).unwrap();
        }
        assert_eq!(output.submits.len(), 1);
        assert_eq!(
            output.next_wakeup, None,
            "configured deadline waits for body send"
        );
        engine.apply_zero_delay_host(arrival, output, &mut work);
        assert_eq!(work.next_wakeup().unwrap(), Some(instant(deadline)));
        // This disabled-delay host sent at readiness. Later engine scheduler
        // admission must neither start nor reset the post-send request timer.
        let admitted = step(
            &mut work,
            arrival + 5,
            &[Observation::Admitted {
                id: id(1),
                at: instant(arrival + 5),
                reused_tokens: 0,
            }],
        )
        .unwrap();
        assert!(admitted.cancels.is_empty());
        assert_eq!(admitted.next_wakeup, Some(instant(deadline)));
        assert!(
            step(&mut work, deadline - 1, &[])
                .unwrap()
                .cancels
                .is_empty()
        );
        let output = step(&mut work, deadline, &[]).unwrap();
        assert_eq!(output.cancels, [id(1)]);
        assert!(!work.is_finished());
        let facts = engine.apply_zero_delay_host(deadline, output, &mut work);
        assert!(engine.complete(deadline).is_empty());
        step(&mut work, deadline, &facts).unwrap();
        assert_eq!(
            success(work, engine.ledger.finish()).ledger().by_status,
            [0, 0, 1, 0]
        );
    }
}

#[test]
fn superseded_cancel_counts_engine_terminal_once_and_stamps_every_rendering() {
    for (cancel, status, expected) in [
        (true, TerminalStatus::Completed, 1),
        (true, TerminalStatus::Rejected, 1),
        (true, TerminalStatus::Failed, 1),
        (true, TerminalStatus::Canceled, 0),
        (false, TerminalStatus::Completed, 0),
        (false, TerminalStatus::Rejected, 0),
        (false, TerminalStatus::Failed, 0),
    ] {
        let mut work = hosted(move |clock, executor| {
            Box::pin(async move {
                let mut pending = Box::pin(executor.execute(request(1)));
                std::future::poll_fn(|cx| {
                    assert!(pending.as_mut().poll(cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                clock.sleep(10).await;
                if cancel {
                    drop(pending);
                } else {
                    pending.await?;
                }
                Ok(())
            })
        });
        let output = work
            .start(
                instant(100),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        let output = zero_delay_host(output, &mut work);
        assert_eq!(output.submits.len(), 1);
        let output = step(&mut work, 110, &[]).unwrap();
        assert_eq!(output.cancels, if cancel { vec![id(1)] } else { vec![] });
        // An outstanding cancel does not invent a terminal. Repeated halt/cancel
        // attempts before delivery must not count as additional supersessions.
        let repeated = work
            .step(StepInput {
                now: instant(110),
                observations: &[],
                halt: cancel.then(|| HaltCause::Host("repeated cancel".into())),
            })
            .unwrap();
        assert!(repeated.cancels.is_empty());
        assert!(!work.is_finished());
        // Only a terminal stamped before the cancel instant can win the race
        // (`terminal_at_or_after_the_cancel_instant_is_refused_not_superseded`).
        let terminal_at = if cancel && status != TerminalStatus::Canceled {
            105
        } else {
            110
        };
        let fact = Observation::Terminal {
            id: id(1),
            at: instant(terminal_at),
            status,
            echo: TerminalEcho {
                arrival: instant(100),
                input_tokens: 2,
            },
            usage: Usage::default(),
            cause: None,
        };
        step(&mut work, 110, &[fact]).unwrap();
        let mut engine = LedgerDigestBuilder::new();
        engine
            .record(id(1), status, instant(terminal_at), 0)
            .unwrap();
        let report = success(work, engine.finish());
        assert_eq!(report.ledger().superseded_cancels, expected);
        assert_eq!(report.ledger().by_status[status as usize], 1);
        assert!(
            report
                .render_text()
                .contains(&format!("Superseded cancels: {expected}"))
        );
        let json = report.to_json();
        assert_eq!(json["ledger"]["superseded_cancels"], expected);
        assert_eq!(json["stamp"]["superseded_cancels"], expected);
        let parent = tempfile::tempdir().unwrap();
        let destination = parent.path().join("report");
        report.write_artifacts(&destination).unwrap();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(destination.join("report.json")).unwrap())
                .unwrap();
        assert_eq!(raw["stamp"]["superseded_cancels"], expected);
        assert_eq!(raw["ledger"]["superseded_cancels"], expected);
        assert!(
            std::fs::read_to_string(destination.join("report.txt"))
                .unwrap()
                .contains(&format!("Superseded cancels: {expected}"))
        );
    }
}

#[test]
fn scrape_is_one_flag_per_batch_not_a_submission() {
    let mut work = hosted(|clock, executor| {
        Box::pin(async move {
            clock.sleep(10).await;
            executor.request_scrape();
            Ok(())
        })
    });
    assert!(
        !work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap()
            .scrape
    );
    let output = step(&mut work, 10, &[]).unwrap();
    assert!(output.scrape);
    assert!(output.submits.is_empty());
    assert!(!step(&mut work, 10, &[]).unwrap().scrape);
}

#[test]
fn a_prewarm_token_is_refused_before_measurement_even_with_a_matching_digest() {
    let mut work = hosted(|_, executor| {
        Box::pin(async move {
            let mut submit = request(1);
            submit.is_prewarm = true;
            executor.execute(submit).await?;
            Ok(())
        })
    });
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut work);
    assert!(output.submits[0].is_prewarm);
    let facts = [
        Observation::Token {
            id: id(1),
            at: instant(2),
            token_id: 7,
        },
        Observation::Terminal {
            id: id(1),
            at: instant(3),
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: instant(0),
                input_tokens: 2,
            },
            usage: Usage::default(),
            cause: None,
        },
    ];
    let error = step(&mut work, 3, &facts)
        .err()
        .expect("suppressed inference cannot produce tokens");
    assert!(matches!(
        error,
        EmbedError::Contract(ContractViolation::EchoMismatch {
            field: "token for a prewarm request",
            ..
        })
    ));
    {
        let state = work.reactor().unwrap().executor.state.borrow();
        let record = &state.records[&id(1)];
        assert!(record.is_prewarm);
        assert!(record.tokens.is_empty());
        assert_eq!(record.first_token, None);
        assert_eq!(record.last_token, None);
    }
    let mut engine = LedgerDigestBuilder::new();
    engine
        .record(id(1), TerminalStatus::Completed, instant(3), 1)
        .unwrap();
    let failed = work
        .finish(engine.finish(), evidence())
        .err()
        .expect("a matching host digest cannot certify contradictory generation");
    assert!(matches!(
        failed.cause,
        FailureCause::Aborted(AbortCause::Contract(ContractViolation::EchoMismatch {
            field: "token for a prewarm request",
            ..
        }))
    ));
    let raw = failed.report.to_json();
    assert!(
        raw.get("records").is_none(),
        "failed reports retain no benchmark rows"
    );
    assert!(
        raw["reason"]
            .as_str()
            .unwrap()
            .contains("token for a prewarm request")
    );
}

#[test]
fn multiple_tokens_use_the_last_content_instant_and_full_ledger_count() {
    let mut work = one_request();
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = [
        Observation::Token {
            id: id(1),
            at: instant(2),
            token_id: 7,
        },
        Observation::Token {
            id: id(1),
            at: instant(3),
            token_id: 8,
        },
        Observation::Terminal {
            id: id(1),
            at: instant(5),
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: instant(0),
                input_tokens: 2,
            },
            usage: Usage::default(),
            cause: None,
        },
    ];
    step(&mut work, 5, &facts).unwrap();
    let mut engine = LedgerDigestBuilder::new();
    engine
        .record(id(1), TerminalStatus::Completed, instant(5), 2)
        .unwrap();
    let json = success(work, engine.finish()).to_json();
    assert_eq!(json["records"][0]["output_tokens"], 2);
    assert_eq!(json["records"][0]["metrics"]["last_content_ns"], 3);
}

#[test]
fn a_token_before_the_previous_token_is_refused_instead_of_misreporting_ttft() {
    // Observations arrive in engine emission order. Accepting a token stamped
    // before the request's previous token would report the later instant as
    // TTFT and the earlier one as the last content, so the batch is refused.
    let mut work = one_request();
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = [
        Observation::Token {
            id: id(1),
            at: instant(3),
            token_id: 7,
        },
        Observation::Token {
            id: id(1),
            at: instant(2),
            token_id: 8,
        },
    ];
    let error = step(&mut work, 5, &facts)
        .err()
        .expect("an out-of-order token must be refused");
    assert!(
        matches!(
            error,
            EmbedError::Contract(ContractViolation::EchoMismatch {
                id: refused,
                field,
            }) if refused == id(1) && field == "token before the previous token"
        ),
        "{error:?}"
    );
}

#[test]
fn a_terminal_before_the_last_token_is_refused_but_equal_instants_are_valid() {
    for terminal_ns in [2, 3] {
        let mut work = one_request();
        zero_delay_host(
            work.start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        let facts = [
            Observation::Token {
                id: id(1),
                at: instant(3),
                token_id: 7,
            },
            Observation::Terminal {
                id: id(1),
                at: instant(terminal_ns),
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival: instant(0),
                    input_tokens: 2,
                },
                usage: Usage::default(),
                cause: None,
            },
        ];
        let result = step(&mut work, 5, &facts);
        let mut engine = LedgerDigestBuilder::new();
        engine
            .record(id(1), TerminalStatus::Completed, instant(terminal_ns), 1)
            .unwrap();
        if terminal_ns < 3 {
            let error = result
                .err()
                .expect("terminal cannot precede accepted content");
            assert!(matches!(
                error,
                EmbedError::Contract(ContractViolation::EchoMismatch {
                    field: "terminal before the last token",
                    ..
                })
            ));
            let failed = work
                .finish(engine.finish(), evidence())
                .err()
                .expect("even a matching engine digest cannot publish impossible timing");
            assert!(matches!(
                failed.cause,
                FailureCause::Aborted(AbortCause::Contract(ContractViolation::EchoMismatch {
                    field: "terminal before the last token",
                    ..
                }))
            ));
        } else {
            result.expect("content and terminal may share an instant");
            let raw = success(work, engine.finish()).to_json();
            assert_eq!(raw["records"][0]["metrics"]["end_ns"], 3);
            assert_eq!(raw["records"][0]["metrics"]["last_content_ns"], 3);
        }
    }
}

#[test]
fn first_poll_is_pending_until_engine_terminal() {
    let mut work = one_request();
    let output = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut work);
    assert_eq!(output.submits.len(), 1);
    assert!(!work.is_finished());
    assert!(work.next_wakeup().unwrap().is_none());
    // No engine event means no completion, even after an arbitrarily large time.
    step(&mut work, 1_000_000, &[]).unwrap();
    assert!(!work.is_finished());
}

#[test]
fn step_past_a_pending_timer_is_refused_instead_of_waking_it_late() {
    // A pending AIPerf timer owns its instant. Stepping past it would collapse
    // every overdue deadline onto the host instant and stamp the released work
    // with the wrong time, so the step must be refused.
    let mut work = hosted(|clock, _executor| {
        Box::pin(async move {
            clock.sleep(1_000).await;
            Ok(())
        })
    });
    let _ = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .expect("start parks on the timer");
    let error = step(&mut work, 5_000, &[])
        .err()
        .expect("overshoot must be refused");
    assert!(
        matches!(
            error,
            EmbedError::Contract(ContractViolation::TimeOvershoot {
                next,
                now,
            }) if next.as_nanos() == 1_000 && now.as_nanos() == 5_000
        ),
        "{error:?}"
    );
}

#[test]
fn an_observation_stamped_after_the_step_instant_is_refused() {
    // Feedback is an engine effect that has already happened, so it can never
    // be stamped later than the step that carries it.
    let mut work = one_request();
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = [Observation::Token {
        id: id(1),
        at: instant(6),
        token_id: 7,
    }];
    let error = step(&mut work, 5, &facts)
        .err()
        .expect("a future observation must be refused");
    assert!(
        matches!(
            error,
            EmbedError::Contract(ContractViolation::FromFuture { id: refused, at, now })
                if refused == id(1) && at == instant(6) && now == instant(5)
        ),
        "{error:?}"
    );
}

#[test]
fn earlier_feedback_is_taken_in_at_the_step_instant() {
    // The seam accepts feedback stamped before the step instant (the host's
    // "earlier feedback"), and the workload reacts
    // to it at the step instant: a newly emitted `SubmitRequest.ready_at` is
    // stamped at that handoff, not backdated to the engine fact. A reaction to a
    // completion at 50 delivered in a step to 100 therefore runs at 100, not
    // 50; a host that wants it at 50 steps to 50, as the four-phase host loop
    // does. Both partitions are valid steps and differ only in that instant.
    for (deliver_at, expected_wakeup) in [(50, 60), (100, 110)] {
        let mut work = hosted(|clock, executor| {
            Box::pin(async move {
                executor.execute(request(1)).await?;
                clock.clone().sleep(10).await;
                executor.execute(request(2)).await?;
                Ok(())
            })
        });
        let mut engine = FakeEngine {
            latency: 50,
            ..Default::default()
        };
        let output = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        assert_eq!(output.next_wakeup, None);
        engine.apply_zero_delay_host(0, output, &mut work);
        // The engine completes request 1 at 50, and the admission fact is
        // stamped at its arrival, 0, earlier than either step instant.
        let facts = engine.complete(50);
        assert!(facts.iter().any(|fact| matches!(
            fact,
            Observation::Admitted { at, .. } if *at == instant(0)
        )));
        let output = step(&mut work, deliver_at, &facts).unwrap();
        assert!(output.submits.is_empty());
        assert_eq!(output.next_wakeup, Some(instant(expected_wakeup)));
        let output = step(&mut work, expected_wakeup, &[]).unwrap();
        assert_eq!(
            output.submits.iter().map(|s| s.id).collect::<Vec<_>>(),
            [id(2)]
        );
    }
}

#[test]
fn a_mismatched_virtual_cutoff_is_refused_before_observations() {
    for limit in [20, 30] {
        let mut work = one_request();
        zero_delay_host(
            work.start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        let facts = [Observation::Terminal {
            id: id(1),
            at: instant(25),
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: instant(0),
                input_tokens: 2,
            },
            usage: Usage::default(),
            cause: None,
        }];
        let error = work
            .step(StepInput {
                now: instant(25),
                observations: &facts,
                halt: Some(HaltCause::VirtualTimeLimit {
                    limit: instant(limit),
                }),
            })
            .err()
            .expect("neither a past nor a future cutoff may accept observations");
        assert!(matches!(
            error,
            EmbedError::Contract(ContractViolation::HaltCutoffMismatch {
                limit: refused,
                now,
            }) if refused == instant(limit) && now == instant(25)
        ));
        let mut engine = LedgerDigestBuilder::new();
        engine
            .record(id(1), TerminalStatus::Completed, instant(25), 0)
            .unwrap();
        let failed = work
            .finish(engine.finish(), evidence())
            .err()
            .expect("a mismatched cutoff cannot publish a Truncated result");
        assert!(matches!(
            failed.cause,
            FailureCause::Aborted(AbortCause::Contract(
                ContractViolation::HaltCutoffMismatch { .. }
            ))
        ));
        assert_eq!(failed.report.to_json()["stamp"]["truncated"], false);
    }
}

#[test]
fn a_host_stop_is_reported_as_halted_not_as_a_time_cutoff() {
    // A virtual-time cutoff is a property of the run; an operator stop is not.
    // Reporting the second as the first misstates why the benchmark ended.
    let mut work = one_request();
    let mut engine = FakeEngine::default();
    engine.apply_zero_delay_host(
        20,
        work.start(
            instant(20),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let output = work
        .step(StepInput {
            now: instant(25),
            observations: &[],
            halt: Some(HaltCause::Host("operator stop".into())),
        })
        .unwrap();
    let facts = engine.apply_zero_delay_host(25, output, &mut work);
    step(&mut work, 25, &facts).unwrap();
    let report = success(work, engine.ledger.finish());
    assert_eq!(report.verdict(), RunVerdict::Halted);
    let json = report.to_json();
    assert_eq!(json["verdict"], "Halted");
    assert_eq!(json["stamp"]["halt"], "operator stop");
    assert_eq!(json["stamp"]["truncated"], false);
    assert!(
        report
            .render_text()
            .contains("Halted by host: operator stop"),
        "the text report must name the stop it shows a verdict for"
    );
}

#[test]
fn a_host_stop_label_accepts_both_bounds() {
    for label in ["x".to_owned(), "y".repeat(MAX_HALT_LABEL_LEN)] {
        let mut work = one_request();
        let batch = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        zero_delay_host(batch, &mut work);
        step_with_halt(&mut work, 1, HaltCause::Host(label)).expect("the label bound is inclusive");
    }
}

#[test]
fn a_later_time_limit_does_not_relabel_a_host_stop() {
    // The drain after a stop can still carry a host-issued time-limit tick.
    // The first cause is the one that stopped the run.
    let mut work = one_request();
    let mut engine = FakeEngine::default();
    engine.apply_zero_delay_host(
        20,
        work.start(
            instant(20),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let output = work
        .step(StepInput {
            now: instant(25),
            observations: &[],
            halt: Some(HaltCause::Host("operator stop".into())),
        })
        .unwrap();
    let facts = engine.apply_zero_delay_host(25, output, &mut work);
    let output = work
        .step(StepInput {
            now: instant(26),
            observations: &facts,
            halt: Some(HaltCause::VirtualTimeLimit { limit: instant(26) }),
        })
        .unwrap();
    let facts = engine.apply_zero_delay_host(26, output, &mut work);
    step(&mut work, 26, &facts).unwrap();
    let report = success(work, engine.ledger.finish());
    assert_eq!(report.verdict(), RunVerdict::Halted);
    assert_eq!(report.to_json()["stamp"]["halt"], "operator stop");
}

#[test]
fn a_failed_report_still_records_the_host_stop() {
    let mut work = one_request();
    let mut engine = FakeEngine::default();
    engine.apply_zero_delay_host(
        20,
        work.start(
            instant(20),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let _ = work
        .step(StepInput {
            now: instant(25),
            observations: &[],
            halt: Some(HaltCause::Host("operator stop".into())),
        })
        .unwrap();
    // Finish without settling the canceled obligation: no benchmark result.
    let failed = work
        .finish(engine.ledger.finish(), evidence())
        .err()
        .expect("an unfinished ledger must not reconcile");
    assert_eq!(failed.report.to_json()["stamp"]["halt"], "operator stop");
}

#[test]
fn a_host_stop_label_must_be_one_bounded_printable_line() {
    for label in [
        String::new(),
        "x".repeat(MAX_HALT_LABEL_LEN + 1),
        // The label is written verbatim into `report.txt`; a newline would
        // forge a report line instead of naming the stop.
        "ok\nSIMULATED".to_string(),
    ] {
        let mut work = one_request();
        let batch = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        zero_delay_host(batch, &mut work);
        let error = step_with_halt(&mut work, 1, HaltCause::Host(label))
            .err()
            .expect("an unbounded halt label must be refused");
        assert!(
            matches!(
                error,
                EmbedError::Contract(ContractViolation::HaltLabel {
                    max: MAX_HALT_LABEL_LEN
                })
            ),
            "{error:?}"
        );
    }
}

fn step_with_halt(
    work: &mut HostedWorkload,
    now: i64,
    halt: HaltCause,
) -> Result<StepOutput, EmbedError> {
    work.step(StepInput {
        now: instant(now),
        observations: &[],
        halt: Some(halt),
    })
}

#[test]
fn a_halt_tied_with_an_engine_event_is_refused_and_poisons_the_run() {
    // A halt is a deadline at its own instant. With no clock timer due, a step
    // carrying a completion stamped h and a halt at h is a host contract
    // violation, exactly like a tie with a due timer: it is refused before the
    // completion is applied and poisons the participant, so the run fails
    // instead of reporting `Completed`. A host that steps wakeup-first (the
    // halt at h before delivering engine work at h) cancels the request, which
    // ends `Canceled`.
    let terminal = |at: i64| Observation::Terminal {
        id: id(1),
        at: instant(at),
        status: TerminalStatus::Completed,
        echo: TerminalEcho {
            arrival: instant(20),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: None,
    };
    let token = |at: i64| Observation::Token {
        id: id(1),
        at: instant(at),
        token_id: 7,
    };
    for (tied, kind) in [(terminal(25), "terminal"), (token(25), "token")] {
        for halt in [
            HaltCause::VirtualTimeLimit { limit: instant(25) },
            HaltCause::Host("operator stop".into()),
        ] {
            let mut work = one_request();
            let mut engine = FakeEngine::default();
            engine.apply_zero_delay_host(
                20,
                work.start(
                    instant(20),
                    aiperf_results::metrics::native_report_observer_factory(),
                    aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
                )
                .unwrap(),
                &mut work,
            );
            let error = work
                .step(StepInput {
                    now: instant(25),
                    observations: std::slice::from_ref(&tied),
                    halt: Some(halt.clone()),
                })
                .err()
                .expect("an engine event tied with a halt must be refused");
            assert!(
                matches!(
                    error,
                    EmbedError::Contract(ContractViolation::DeadlineTie { kind: k, .. }) if k == kind
                ),
                "{error:?}"
            );
            assert!(matches!(
                step_with_halt(&mut work, 25, halt.clone()),
                Err(EmbedError::Contract(ContractViolation::Poisoned))
            ));
            let failed = match work.finish(engine.ledger.finish(), evidence()) {
                Err(failed) => failed,
                Ok(_) => panic!("a refused halt tie must not finish successfully"),
            };
            assert!(
                matches!(
                    failed.cause,
                    FailureCause::Aborted(AbortCause::Contract(ContractViolation::DeadlineTie {
                        kind: k,
                        ..
                    })) if k == kind
                ),
                "{:?}",
                failed.cause
            );

            // Control: the wakeup-first host steps the halt alone at h; the
            // engine then returns the cancellation, and the request is Canceled.
            let mut work = one_request();
            let mut engine = FakeEngine::default();
            engine.apply_zero_delay_host(
                20,
                work.start(
                    instant(20),
                    aiperf_results::metrics::native_report_observer_factory(),
                    aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
                )
                .unwrap(),
                &mut work,
            );
            let output = step_with_halt(&mut work, 25, halt).unwrap();
            assert_eq!(output.cancels, [id(1)]);
            let facts = engine.apply_zero_delay_host(25, output, &mut work);
            assert!(
                matches!(
                    facts.as_slice(),
                    [Observation::Terminal {
                        status: TerminalStatus::Canceled,
                        ..
                    }]
                ),
                "{facts:?}"
            );
            step(&mut work, 25, &facts).unwrap();
            let report = success(work, engine.ledger.finish());
            assert_eq!(report.to_json()["records"][0]["outcome"], "Canceled");
        }
    }
}

/// Assert `error` is `PastCancellation` for request 1 at `at` against a cancel
/// or halt at `canceled_at`.
fn assert_past_cancellation(error: &EmbedError, kind: &str, at: i64, canceled_at: i64) {
    assert!(
        matches!(
            error,
            EmbedError::Contract(ContractViolation::PastCancellation {
                id: refused,
                at: seen,
                canceled_at: cut,
                kind: k,
            }) if *refused == id(1) && *seen == instant(at)
                && *cut == instant(canceled_at) && *k == kind
        ),
        "{error:?}"
    );
}

#[test]
fn terminal_at_or_after_the_cancel_instant_is_refused_not_superseded() {
    // A cancel decided at t is applied before engine work at t settles, so the
    // engine owes `Canceled`. A completion stamped at t delivered in a later
    // same-instant step, or one stamped after t, is not a superseding race: it
    // is refused and poisons the run instead of counting as superseded.
    let completed = |at: i64, status| Observation::Terminal {
        id: id(1),
        at: instant(at),
        status,
        echo: TerminalEcho {
            arrival: instant(100),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: None,
    };
    let token = |at: i64| Observation::Token {
        id: id(1),
        at: instant(at),
        token_id: 7,
    };
    let cases = [
        (110, completed(110, TerminalStatus::Completed), "terminal"),
        (110, completed(110, TerminalStatus::Rejected), "terminal"),
        (110, completed(110, TerminalStatus::Failed), "terminal"),
        (110, token(110), "token"),
        (120, completed(120, TerminalStatus::Completed), "terminal"),
    ];
    for (now, fact, kind) in cases {
        let mut work = hosted(|clock, executor| {
            Box::pin(async move {
                let mut pending = Box::pin(executor.execute(request(1)));
                std::future::poll_fn(|cx| {
                    assert!(pending.as_mut().poll(cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                clock.sleep(10).await;
                drop(pending);
                Ok(())
            })
        });
        zero_delay_host(
            work.start(
                instant(100),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        assert_eq!(step(&mut work, 110, &[]).unwrap().cancels, [id(1)]);
        let error = step(&mut work, now, std::slice::from_ref(&fact))
            .err()
            .expect("engine work at or after the cancel must be refused");
        assert_past_cancellation(&error, kind, now, 110);
        assert!(matches!(
            step(&mut work, now, &[]),
            Err(EmbedError::Contract(ContractViolation::Poisoned))
        ));
    }
}

#[test]
fn a_recorded_halt_refuses_engine_work_after_it_on_later_steps() {
    // A halt at h ends every request at h. The tie guard sees only the halting
    // step; the recorded halt must hold on every later step too, so neither a
    // completion stamped h in the next same-instant step nor anything stamped
    // after h can turn into a `Completed` request in a `Truncated` report.
    let terminal = |at: i64, status| Observation::Terminal {
        id: id(1),
        at: instant(at),
        status,
        echo: TerminalEcho {
            arrival: instant(0),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: None,
    };
    let halted = || {
        let mut work = one_request();
        let mut engine = FakeEngine::default();
        engine.apply_zero_delay_host(
            0,
            work.start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
            &mut work,
        );
        let output = step_with_halt(
            &mut work,
            100,
            HaltCause::VirtualTimeLimit {
                limit: instant(100),
            },
        )
        .unwrap();
        assert_eq!(output.cancels, [id(1)]);
        (work, engine)
    };
    let refused = [
        (100, terminal(100, TerminalStatus::Completed), "terminal"),
        (101, terminal(101, TerminalStatus::Completed), "terminal"),
        (101, terminal(101, TerminalStatus::Canceled), "terminal"),
        // A cancellation acknowledgment stamped before the halt it
        // acknowledges records a terminal that predates the decision.
        (100, terminal(90, TerminalStatus::Canceled), "terminal"),
        (
            101,
            Observation::Token {
                id: id(1),
                at: instant(101),
                token_id: 7,
            },
            "token",
        ),
    ];
    for (now, fact, kind) in refused {
        // The refusal names the observation's own stamp, which differs from
        // the step instant for the acknowledgment stamped before the halt.
        let stamped = match &fact {
            Observation::Terminal { at, .. } | Observation::Token { at, .. } => at.as_nanos(),
            other => panic!("only engine work is refused: {other:?}"),
        };
        let (mut work, engine) = halted();
        let error = step(&mut work, now, std::slice::from_ref(&fact))
            .err()
            .expect("engine work past the halt must be refused");
        assert_past_cancellation(&error, kind, stamped, 100);
        let failed = match work.finish(engine.ledger.finish(), evidence()) {
            Err(failed) => failed,
            Ok(_) => panic!("engine work past a halt must not finish successfully"),
        };
        assert!(
            matches!(
                failed.cause,
                FailureCause::Aborted(AbortCause::Contract(
                    ContractViolation::PastCancellation { .. }
                ))
            ),
            "{:?}",
            failed.cause
        );
    }

    // Controls. The engine's `Canceled` at h is the owed answer; a completion
    // stamped before h won the race and supersedes the halt's cancel.
    for (fact, outcome, superseded) in [
        (terminal(100, TerminalStatus::Canceled), "Canceled", 0),
        (terminal(90, TerminalStatus::Completed), "Completed", 1),
    ] {
        let (mut work, _) = halted();
        step(&mut work, 100, std::slice::from_ref(&fact)).unwrap();
        let Observation::Terminal { status, at, .. } = fact else {
            panic!("controls are terminals")
        };
        let mut ledger = LedgerDigestBuilder::new();
        ledger.record(id(1), status, at, 0).unwrap();
        let report = success(work, ledger.finish());
        assert_eq!(report.to_json()["records"][0]["outcome"], outcome);
        assert_eq!(report.ledger().superseded_cancels, superseded);
    }
}

#[test]
fn already_due_sleeps_submit_in_arming_order_not_poll_order() {
    // Timer order is arming order: a sleep already due
    // when armed takes its registration sequence at its effective deadline, so
    // its continuation runs in arming order, not executor poll order.
    for arm_one_first in [true, false] {
        let mut work = hosted(move |clock, executor| {
            Box::pin(async move {
                let (one, two) = if arm_one_first {
                    let one = clock.clone().sleep_until(0);
                    (one, clock.clone().sleep_until(-5))
                } else {
                    let two = clock.clone().sleep_until(-5);
                    (clock.clone().sleep_until(0), two)
                };
                // Request 2's task is spawned, and so first polled, either way.
                let second = executor.clone();
                tokio::task::spawn_local(async move {
                    two.await;
                    let _ = second.execute(request(2)).await;
                });
                tokio::task::spawn_local(async move {
                    one.await;
                    let _ = executor.execute(request(1)).await;
                });
                Ok(())
            })
        });
        let output = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        let output = zero_delay_host(output, &mut work);
        let expected = if arm_one_first {
            [id(1), id(2)]
        } else {
            [id(2), id(1)]
        };
        assert_eq!(
            output
                .submits
                .iter()
                .map(|submit| submit.id)
                .collect::<Vec<_>>(),
            expected,
            "arm_one_first={arm_one_first}"
        );
        assert_eq!(output.next_wakeup, None, "no due timer is left armed");
    }
}

#[test]
fn terminal_cache_read_usage_reaches_the_report_record() {
    // The engine's cache-read count is a reported fact; it must survive the
    // terminal into the published per-request record, not be discarded.
    let mut work = one_request();
    zero_delay_host(
        work.start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap(),
        &mut work,
    );
    let facts = [Observation::Terminal {
        id: id(1),
        at: instant(5),
        status: TerminalStatus::Completed,
        echo: TerminalEcho {
            arrival: instant(0),
            input_tokens: 2,
        },
        usage: Usage {
            cached_tokens: Some(7),
        },
        cause: None,
    }];
    step(&mut work, 5, &facts).unwrap();
    let mut engine = LedgerDigestBuilder::new();
    engine
        .record(id(1), TerminalStatus::Completed, instant(5), 0)
        .unwrap();
    let json = success(work, engine.finish()).to_json();
    assert_eq!(
        json["records"][0]["metrics"]["usage"]["prompt_cache_read_tokens"], 7,
        "{json}"
    );
}

#[test]
fn an_engine_event_tied_with_a_due_deadline_is_refused() {
    // A workload deadline at t wins against an engine completion at t. The
    // host must settle the timer's effects before delivering engine truth for
    // the same instant, so a step that carries both is a host contract fault.
    let make = || {
        hosted(|clock, executor| {
            Box::pin(async move {
                let request = executor.execute(request(1));
                let deadline = clock.sleep(10);
                let (outcome, ()) = tokio::join!(request, deadline);
                outcome?;
                Ok(())
            })
        })
    };
    let terminal = |at: i64| Observation::Terminal {
        id: id(1),
        at: instant(at),
        status: TerminalStatus::Completed,
        echo: TerminalEcho {
            arrival: instant(0),
            input_tokens: 2,
        },
        usage: Usage::default(),
        cause: None,
    };

    let mut tied = make();
    let output = tied
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let output = zero_delay_host(output, &mut tied);
    assert_eq!(output.next_wakeup, Some(instant(10)));
    let error = step(&mut tied, 10, &[terminal(10)])
        .err()
        .expect("a completion tied with a due deadline must be refused");
    assert!(
        matches!(
            error,
            EmbedError::Contract(ContractViolation::DeadlineTie {
                kind: "terminal",
                ..
            })
        ),
        "{error:?}"
    );

    let token = |at| Observation::Token {
        id: id(1),
        at: instant(at),
        token_id: 7,
    };
    let mut tied_token = make();
    zero_delay_host(
        tied_token
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
        &mut tied_token,
    );
    let error = step(&mut tied_token, 10, &[token(10)])
        .err()
        .expect("a token tied with a due deadline must be refused");
    assert!(
        matches!(
            error,
            EmbedError::Contract(ContractViolation::DeadlineTie { kind: "token", .. })
        ),
        "{error:?}"
    );

    // Controls: observations before the deadline are ordinary engine truth.
    let mut early_token = make();
    zero_delay_host(
        early_token
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
        &mut early_token,
    );
    step(&mut early_token, 5, &[token(5)]).expect("a token before the deadline is accepted");
    let mut early = make();
    zero_delay_host(
        early
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap(),
        &mut early,
    );
    step(&mut early, 5, &[terminal(5)]).expect("a completion before the deadline is accepted");
}

#[test]
fn source_issue_and_worker_drop_survive_delayed_transport_and_engine_admission() {
    use aiperf_core::request_execution::dispatch::RequestExecutor;
    const MS: i64 = 1_000_000;
    for worker_drop_ns in [None, Some(3 * MS)] {
        let mut work = hosted(move |clock, executor| {
            Box::pin(async move {
                // This fixture's source really issues credit at 0 and drops the
                // request at 3ms; no host admission is used as worker evidence.
                let mut scope = crate::hosted::executor::IssuedScope {
                    issued_ns: 0,
                    has_credit_timestamp: true,
                    worker_drop_ns: None,
                    authored_schedule_ns: None,
                    authored_schedule_at_ns: None,
                    in_results: true,
                    collect_adaptive: false,
                    scheduled_phase: None,
                };
                clock.clone().sleep(3 * MS).await;
                scope.worker_drop_ns = worker_drop_ns.map(|_| clock.now_ns());
                executor
                    .state
                    .borrow_mut()
                    .issued_scopes
                    .insert(id(1), scope);
                executor.stage(request(1))?;
                let calls = std::cell::Cell::new(0);
                let outcome = executor
                    .execute_measured(native_turn(), native_context(), &|ttft| {
                        assert_eq!(ttft, 10 * MS);
                        calls.set(calls.get() + 1);
                    })
                    .await
                    .map_err(|error| EmbedError::Execution(error.into()))?;
                assert_eq!(calls.get(), 1);
                assert_eq!(outcome.result.unwrap().outcome.start_ns, 5 * MS);
                Ok(())
            })
        });
        let initial = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        assert!(initial.submits.is_empty());
        let handed_off = step(&mut work, 3 * MS, &[]).unwrap();
        assert_eq!(handed_off.submits[0].ready_at, instant(3 * MS));
        step(
            &mut work,
            5 * MS,
            &[Observation::TransportStarted {
                id: id(1),
                at: instant(5 * MS),
            }],
        )
        .unwrap();
        step(
            &mut work,
            7 * MS,
            &[Observation::RequestSent {
                id: id(1),
                at: instant(7 * MS),
            }],
        )
        .unwrap();
        step(
            &mut work,
            9 * MS,
            &[Observation::EngineArrived {
                id: id(1),
                at: instant(9 * MS),
            }],
        )
        .unwrap();
        // Re-admission must not reset start, credit, drop, or TTFT.
        for at in [11 * MS, 12 * MS] {
            step(
                &mut work,
                at,
                &[Observation::Admitted {
                    id: id(1),
                    at: instant(at),
                    reused_tokens: 0,
                }],
            )
            .unwrap();
        }
        step(
            &mut work,
            15 * MS,
            &[Observation::Token {
                id: id(1),
                at: instant(15 * MS),
                token_id: 7,
            }],
        )
        .unwrap();
        step(
            &mut work,
            29 * MS,
            &[
                Observation::Token {
                    id: id(1),
                    at: instant(25 * MS),
                    token_id: 8,
                },
                Observation::Terminal {
                    id: id(1),
                    at: instant(29 * MS),
                    status: TerminalStatus::Completed,
                    echo: TerminalEcho {
                        arrival: instant(9 * MS),
                        input_tokens: 2,
                    },
                    usage: Usage::default(),
                    cause: None,
                },
            ],
        )
        .unwrap();
        let mut engine = LedgerDigestBuilder::new();
        engine
            .record(id(1), TerminalStatus::Completed, instant(29 * MS), 2)
            .unwrap();
        let raw = success(work, engine.finish()).to_json();
        let record: aiperf_core::model::metrics::RecordIngest =
            serde_json::from_value(raw["records"][0]["metrics"].clone()).unwrap();
        assert_eq!(record.admit_ns, Some(0));
        assert_eq!(record.credit_drop_ns, worker_drop_ns);
        assert_eq!(record.start_ns, 5 * MS);
        assert_eq!(record.latency_ns(), 20 * MS);
        assert_eq!(record.start_ns - record.admit_ns.unwrap(), 5 * MS);
        if let Some(drop) = record.credit_drop_ns {
            assert_eq!(record.start_ns - drop, 2 * MS);
        } else {
            assert!(
                raw["stamp"]["weakened_conditions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|value| value.contains("worker"))),
                "{raw}"
            );
        }
        assert_eq!(
            raw["records"][0]["simulation_timing"]["transport_to_sent_ns"],
            2 * MS
        );
        assert_eq!(
            raw["records"][0]["simulation_timing"]["sent_to_engine_ns"],
            2 * MS
        );
    }
}
