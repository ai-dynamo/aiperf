// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public hosted lifecycle proof with independently scripted client and engine facts.

use aiperf_workloads::hosted::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const MS: i64 = 1_000_000;
const ORIGIN: i64 = 1_000_000_000;

fn at(ms: i64) -> SimInstant {
    SimInstant::from_nanos(ORIGIN + ms * MS)
}

fn fixture(
    cancellation_ms: Option<i64>,
    requests: u64,
) -> (tempfile::TempDir, HostedWorkload, SubmitRequest) {
    let root = tempfile::tempdir().unwrap();
    let mut phase = json!({
        "name": "measure", "kind": "profiling", "type": "concurrency",
        "concurrency": 1, "requests": requests
    });
    if let Some(delay) = cancellation_ms {
        phase["cancellation"] = json!({"rate": 100.0, "delay": delay as f64 / 1_000.0});
    }
    let document = json!({
        "schemaVersion": "2.0", "randomSeed": 17,
        "benchmark": {
            "model": "mock-model",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
            "tokenizer": {"name": "builtin"},
            "dataset": {"type": "synthetic", "entries": 1, "prompts": {"isl": 4, "osl": 2}},
            "phases": [phase],
            "artifacts": {"dir": root.path().join("native-unused")}
        }
    })
    .to_string();
    let mut work = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap()
    .participant(HostDisclosure {
        label: "independent scripted lifecycle".into(),
        facts: BTreeMap::from([
            (
                "client_path_model".into(),
                "scripted sensitivity profile; not calibrated".into(),
            ),
            (
                "worker_drop".into(),
                "not modeled; no worker-drop observation".into(),
            ),
            (
                "connection_attribution".into(),
                "unavailable; generic lifecycle intervals only".into(),
            ),
        ]),
    })
    .unwrap();
    let mut output = work
        .start(
            at(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert_eq!(output.submits.len(), 1);
    assert!(output.cancels.is_empty());
    let request = output.submits.remove(0);
    assert_eq!(request.ready_at, at(0));
    (root, work, request)
}

fn step(work: &mut HostedWorkload, ms: i64, facts: &[Observation]) -> StepOutput {
    work.step(StepInput {
        now: at(ms),
        observations: facts,
        halt: None,
    })
    .unwrap()
}

fn start(work: &mut HostedWorkload, id: RequestId, ms: i64) {
    let output = step(
        work,
        ms,
        &[Observation::TransportStarted { id, at: at(ms) }],
    );
    assert!(output.submits.is_empty());
    assert!(output.cancels.is_empty());
}

fn sent(work: &mut HostedWorkload, id: RequestId, ms: i64) -> StepOutput {
    step(work, ms, &[Observation::RequestSent { id, at: at(ms) }])
}

fn arrive(work: &mut HostedWorkload, id: RequestId, ms: i64) {
    let output = step(work, ms, &[Observation::EngineArrived { id, at: at(ms) }]);
    assert!(output.submits.is_empty());
    assert!(output.cancels.is_empty());
}

fn terminal(
    request: &SubmitRequest,
    arrival_ms: i64,
    end_ms: i64,
    status: TerminalStatus,
) -> Observation {
    Observation::Terminal {
        id: request.id,
        at: at(end_ms),
        status,
        echo: TerminalEcho {
            arrival: at(arrival_ms),
            input_tokens: request.prompt.ids.len() as u32,
        },
        usage: Usage::default(),
        cause: None,
    }
}

fn finish(
    work: HostedWorkload,
    records: &[(RequestId, TerminalStatus, i64, u32)],
) -> WorkloadReport {
    assert!(
        work.is_finished(),
        "all client and engine obligations must drain"
    );
    let mut engine = LedgerDigestBuilder::new();
    for &(id, status, end_ms, tokens) in records {
        // This fixture's independent engine facts, not a digest of participant output.
        engine.record(id, status, at(end_ms), tokens).unwrap();
    }
    work.finish(
        engine.finish(),
        EngineEvidence {
            format: "independent-script".into(),
            body: json!({"engine_records": records.len()}),
        },
    )
    .unwrap_or_else(|failed| panic!("unexpected reconciliation failure: {:?}", failed.cause))
}

fn native_row(report: &Value) -> &Value {
    &report["records"][0]["metrics"]
}

#[test]
fn delayed_lifecycle_reaches_published_native_records_without_double_counting() {
    let (root, mut work, request) = fixture(None, 1);
    start(&mut work, request.id, 2);
    assert!(sent(&mut work, request.id, 5).cancels.is_empty());
    arrive(&mut work, request.id, 5);
    // Scheduler admission is deliberately later than transport/engine arrival.
    step(
        &mut work,
        12,
        &[Observation::Admitted {
            id: request.id,
            at: at(12),
            reused_tokens: 0,
        }],
    );
    step(
        &mut work,
        25,
        &[Observation::Token {
            id: request.id,
            at: at(25),
            token_id: 7,
        }],
    );
    step(
        &mut work,
        45,
        &[Observation::Token {
            id: request.id,
            at: at(45),
            token_id: 8,
        }],
    );
    step(
        &mut work,
        49,
        &[terminal(&request, 5, 49, TerminalStatus::Completed)],
    );
    let report = finish(work, &[(request.id, TerminalStatus::Completed, 49, 2)]);
    let dir = root.path().join("published");
    report.write_artifacts(&dir).unwrap();
    let raw: Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    let text = std::fs::read_to_string(dir.join("report.txt")).unwrap();
    assert!(text.starts_with("SIMULATED"));
    assert!(text.contains("not calibrated"));
    let row = native_row(&raw);
    assert_eq!(row["start_ns"], 2 * MS);
    assert_eq!(row["first_token_ns"], 25 * MS);
    assert_eq!(row["last_content_ns"], 45 * MS);
    assert_eq!(row["end_ns"], 49 * MS);
    assert!(
        row["credit_drop_ns"].is_null(),
        "engine admission must not fabricate worker drop"
    );
    let ingest: aiperf_core::model::metrics::RecordIngest =
        serde_json::from_value(row.clone()).unwrap();
    assert_eq!(ingest.latency_ns(), 43 * MS);
    assert_eq!(ingest.first_token_ns.unwrap() - ingest.start_ns, 23 * MS);
    let timing = &raw["records"][0]["simulation_timing"];
    assert_eq!(timing["ready_at_ns"], at(0).as_nanos());
    assert_eq!(timing["transport_started_at_ns"], at(2).as_nanos());
    assert_eq!(timing["request_sent_at_ns"], at(5).as_nanos());
    assert_eq!(timing["engine_arrived_at_ns"], at(5).as_nanos());
    assert_eq!(timing["ready_to_transport_ns"], 2 * MS);
    assert_eq!(timing["transport_to_sent_ns"], 3 * MS);
    assert_eq!(timing["ready_to_content_ns"], 45 * MS);
    assert_eq!(timing["transport_to_terminal_ns"], 47 * MS);
    assert!(timing["worker_drop_at_ns"].is_null());
    assert!(timing["authored_schedule_ns"].is_null());
    assert_eq!(raw["stamp"]["embed_contract_version"], 1);
    assert_eq!(
        raw["host"]["facts"]["connection_attribution"],
        "unavailable; generic lifecycle intervals only"
    );
    let serialized = serde_json::to_string(row).unwrap();
    assert!(!serialized.contains("http_req_connection_overhead"));
    assert!(!serialized.contains("http_req_dns_lookup"));
}

fn run_fixed_service(dispatch: i64, to_sent: i64, to_arrival: i64, terminal_tail: i64) -> Value {
    let (_root, mut work, request) = fixture(None, 1);
    start(&mut work, request.id, dispatch);
    assert!(
        sent(&mut work, request.id, dispatch + to_sent)
            .cancels
            .is_empty()
    );
    let arrival = dispatch + to_sent + to_arrival;
    arrive(&mut work, request.id, arrival);
    step(
        &mut work,
        arrival + 20,
        &[Observation::Token {
            id: request.id,
            at: at(arrival + 20),
            token_id: 7,
        }],
    );
    step(
        &mut work,
        arrival + 40,
        &[Observation::Token {
            id: request.id,
            at: at(arrival + 40),
            token_id: 8,
        }],
    );
    let end = arrival + 40 + terminal_tail;
    step(
        &mut work,
        end,
        &[terminal(&request, arrival, end, TerminalStatus::Completed)],
    );
    finish(work, &[(request.id, TerminalStatus::Completed, end, 2)]).to_json()
}

#[test]
fn dispatch_delay_changes_schedule_relative_time_not_fixed_service_native_latency() {
    let early = run_fixed_service(2, 3, 0, 4);
    let late = run_fixed_service(10, 3, 0, 4);
    for report in [&early, &late] {
        let row = native_row(report);
        let start = row["start_ns"].as_i64().unwrap();
        assert_eq!(row["first_token_ns"].as_i64().unwrap() - start, 23 * MS);
        assert_eq!(row["last_content_ns"].as_i64().unwrap() - start, 43 * MS);
    }
    assert_eq!(
        native_row(&late)["last_content_ns"].as_i64().unwrap()
            - native_row(&early)["last_content_ns"].as_i64().unwrap(),
        8 * MS
    );
}

#[test]
fn unequal_send_and_arrival_cost_is_included_once_without_connection_attribution() {
    let report = run_fixed_service(2, 4, 3, 0);
    let row = native_row(&report);
    assert_eq!(row["start_ns"], 2 * MS);
    assert_eq!(row["first_token_ns"], 29 * MS);
    assert_eq!(row["last_content_ns"], 49 * MS);
    assert_eq!(
        row["last_content_ns"].as_i64().unwrap() - row["start_ns"].as_i64().unwrap(),
        47 * MS
    );
    assert!(
        report["host"]["facts"]["connection_attribution"]
            .as_str()
            .unwrap()
            .starts_with("unavailable")
    );
}

#[test]
fn explicitly_disabled_client_stages_use_same_instant_feedback_rounds() {
    let report = run_fixed_service(0, 0, 0, 0);
    assert_eq!(native_row(&report)["start_ns"], 0);
    assert_eq!(native_row(&report)["first_token_ns"], 20 * MS);
    assert_eq!(native_row(&report)["last_content_ns"], 40 * MS);
}

#[test]
fn configured_cancellation_starts_after_body_send_and_still_requires_engine_ack() {
    let (_root, mut work, request) = fixture(Some(10), 1);
    start(&mut work, request.id, 2);
    let output = sent(&mut work, request.id, 5);
    assert_eq!(output.next_wakeup, Some(at(15)));
    arrive(&mut work, request.id, 5);
    assert!(step(&mut work, 12, &[]).cancels.is_empty());
    let output = step(&mut work, 15, &[]);
    assert_eq!(output.cancels, [request.id]);
    assert!(!work.is_finished());
    step(
        &mut work,
        15,
        &[terminal(&request, 5, 15, TerminalStatus::Canceled)],
    );
    let raw = finish(work, &[(request.id, TerminalStatus::Canceled, 15, 0)]).to_json();
    assert_eq!(native_row(&raw)["error_details"]["code"], 499);
    assert_eq!(native_row(&raw)["cancellation_observed_ns"], 15 * MS);
    assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 1, 0]));
    assert_eq!(
        raw["simulation"]["results"]["by_status"],
        json!([0, 0, 0, 1])
    );
    assert_eq!(raw["ledger"]["engine_arrived"], 1);
    assert_eq!(raw["ledger"]["client_only"], 0);
}

#[test]
fn historical_client_failure_supersedes_cancel_without_entering_engine_counts() {
    let (_root, mut work, request) = fixture(Some(2), 1);
    start(&mut work, request.id, 2);
    assert_eq!(sent(&mut work, request.id, 3).next_wakeup, Some(at(5)));
    assert_eq!(step(&mut work, 5, &[]).cancels, [request.id]);
    // The actual client failure occurred before cancellation, but feedback was
    // delivered after the due timer. Its timestamp, not delivery time, wins.
    step(
        &mut work,
        5,
        &[Observation::TerminalBeforeEngine {
            id: request.id,
            at: at(4),
            outcome: ClientOutcome::Failed,
        }],
    );
    let raw = finish(work, &[]).to_json();
    assert_eq!(raw["ledger"]["superseded_cancels"], 1);
    assert_eq!(raw["ledger"]["engine_arrived"], 0);
    assert_eq!(raw["ledger"]["client_only"], 1);
    assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 0, 0]));
    assert_eq!(native_row(&raw)["end_ns"], 4 * MS);
    assert_eq!(native_row(&raw)["cancellation_observed_ns"], 5 * MS);
    assert_eq!(raw["records"][0]["normalized_outcome"], "Failed");
}

#[test]
fn client_failure_before_engine_has_native_record_but_no_engine_digest_entry() {
    let (_root, mut work, request) = fixture(None, 1);
    start(&mut work, request.id, 2);
    step(
        &mut work,
        4,
        &[Observation::TerminalBeforeEngine {
            id: request.id,
            at: at(4),
            outcome: ClientOutcome::Failed,
        }],
    );
    let raw = finish(work, &[]).to_json();
    let row = native_row(&raw);
    assert_eq!(row["start_ns"], 2 * MS);
    assert_eq!(row["end_ns"], 4 * MS);
    assert!(row["first_token_ns"].is_null());
    assert!(row["errored"].as_bool().unwrap());
    assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 0, 0]));
    assert_eq!(raw["ledger"]["transport_started"], 1);
    assert_eq!(raw["ledger"]["engine_arrived"], 0);
    assert_eq!(raw["ledger"]["client_only"], 1);
    assert_eq!(raw["simulation"]["results"]["requests"], 1);
    assert_eq!(
        raw["simulation"]["results"]["by_status"],
        json!([0, 0, 0, 1])
    );
}

fn halt(work: &mut HostedWorkload, ms: i64) -> StepOutput {
    work.step(StepInput {
        now: at(ms),
        observations: &[],
        halt: Some(HaltCause::Host("fixture stop".into())),
    })
    .unwrap()
}

#[test]
fn halted_before_transport_waits_for_withdrawal_without_fabricating_latency() {
    let (_root, mut work, request) = fixture(None, 1);
    assert_eq!(halt(&mut work, 1).cancels, [request.id]);
    assert!(!work.is_finished());
    step(
        &mut work,
        1,
        &[Observation::WithdrawnBeforeDispatch {
            id: request.id,
            at: at(1),
        }],
    );
    let raw = finish(work, &[]).to_json();
    assert!(native_row(&raw).is_null());
    assert_eq!(raw["ledger"]["withdrawn"], 1);
    assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 0, 0]));
}

#[test]
fn halted_during_connection_has_client_only_cancellation_and_no_engine_terminal() {
    let (_root, mut work, request) = fixture(None, 1);
    start(&mut work, request.id, 2);
    assert_eq!(halt(&mut work, 3).cancels, [request.id]);
    step(
        &mut work,
        3,
        &[Observation::TerminalBeforeEngine {
            id: request.id,
            at: at(3),
            outcome: ClientOutcome::Canceled,
        }],
    );
    let raw = finish(work, &[]).to_json();
    assert_eq!(native_row(&raw)["start_ns"], 2 * MS);
    assert_eq!(native_row(&raw)["canceled"], true);
    assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 0, 0]));
}

#[test]
fn missing_client_cancellation_ack_cannot_finish_successfully() {
    let (_root, mut work, request) = fixture(None, 1);
    assert_eq!(halt(&mut work, 1).cancels, [request.id]);
    assert!(!work.is_finished());
    assert!(
        work.finish(
            LedgerDigestBuilder::new().finish(),
            EngineEvidence {
                format: "none".into(),
                body: Value::Null
            }
        )
        .is_err()
    );
}

#[test]
fn hard_halt_refuses_future_client_events_and_engine_resurrection() {
    for case in 0..3 {
        let (_root, mut work, request) = fixture(None, 1);
        if case != 0 {
            start(&mut work, request.id, 1);
        }
        assert_eq!(halt(&mut work, 2).cancels, [request.id]);
        let stale = match case {
            0 => Observation::TransportStarted {
                id: request.id,
                at: at(3),
            },
            1 => Observation::RequestSent {
                id: request.id,
                at: at(3),
            },
            _ => Observation::EngineArrived {
                id: request.id,
                at: at(3),
            },
        };
        assert!(
            work.step(StepInput {
                now: at(3),
                observations: &[stale],
                halt: None
            })
            .is_err()
        );
        assert!(!work.is_finished());
    }
}

#[test]
fn lifecycle_feedback_cannot_cross_newly_armed_deadline_in_one_batch() {
    let (_root, mut work, request) = fixture(Some(0), 1);
    start(&mut work, request.id, 2);
    let error = work.step(StepInput {
        now: at(5),
        observations: &[
            Observation::RequestSent {
                id: request.id,
                at: at(5),
            },
            Observation::EngineArrived {
                id: request.id,
                at: at(5),
            },
            terminal(&request, 5, 5, TerminalStatus::Completed),
        ],
        halt: None,
    });
    assert!(
        error.is_err(),
        "host must close post-send cancellation before engine completion"
    );
    assert!(!work.is_finished());
}

#[test]
fn zero_post_send_delay_cancels_before_engine_arrival_without_engine_ledger_entry() {
    let (_root, mut work, request) = fixture(Some(0), 1);
    start(&mut work, request.id, 2);
    let output = sent(&mut work, request.id, 5);
    assert_eq!(output.cancels, [request.id]);
    assert!(!work.is_finished());
    step(
        &mut work,
        5,
        &[Observation::TerminalBeforeEngine {
            id: request.id,
            at: at(5),
            outcome: ClientOutcome::Canceled,
        }],
    );
    let raw = finish(work, &[]).to_json();
    assert_eq!(native_row(&raw)["error_details"]["code"], 499);
    assert_eq!(raw["ledger"]["by_status"], json!([0, 0, 0, 0]));
}

#[test]
fn early_engine_response_does_not_require_body_send_completion() {
    let (_root, mut work, request) = fixture(Some(10), 1);
    start(&mut work, request.id, 2);
    arrive(&mut work, request.id, 3);
    step(
        &mut work,
        4,
        &[terminal(&request, 3, 4, TerminalStatus::Rejected)],
    );
    let raw = finish(work, &[(request.id, TerminalStatus::Rejected, 4, 0)]).to_json();
    assert!(raw["records"][0]["simulation_timing"]["request_sent_at_ns"].is_null());
    assert_eq!(native_row(&raw)["start_ns"], 2 * MS);
    assert_eq!(native_row(&raw)["end_ns"], 4 * MS);
    assert!(native_row(&raw)["first_token_ns"].is_null());
}

#[test]
fn engine_arrival_can_precede_body_send_completion_without_fake_transit_duration() {
    let (_root, mut work, request) = fixture(None, 1);
    start(&mut work, request.id, 2);
    arrive(&mut work, request.id, 3);
    assert!(sent(&mut work, request.id, 5).cancels.is_empty());
    step(
        &mut work,
        6,
        &[
            Observation::Token {
                id: request.id,
                at: at(6),
                token_id: 7,
            },
            terminal(&request, 3, 6, TerminalStatus::Completed),
        ],
    );
    let raw = finish(work, &[(request.id, TerminalStatus::Completed, 6, 1)]).to_json();
    assert_eq!(
        raw["records"][0]["simulation_timing"]["sent_to_engine_ns"],
        -2 * MS
    );
    assert_eq!(native_row(&raw)["start_ns"], 2 * MS);
}

#[test]
fn invalid_lifecycle_sequences_poison_instead_of_inventing_missing_milestones() {
    for case in 0..7 {
        let (_root, mut work, request) = fixture(None, 1);
        let id = request.id;
        let bad = match case {
            0 => Observation::RequestSent { id, at: at(2) },
            1 => Observation::EngineArrived { id, at: at(2) },
            2 => Observation::Token {
                id,
                at: at(2),
                token_id: 7,
            },
            3 => Observation::WithdrawnBeforeDispatch { id, at: at(2) },
            4 => Observation::TransportStarted {
                id: RequestId::from_uuid_bytes([255; 16]),
                at: at(2),
            },
            5 => {
                start(&mut work, id, 1);
                Observation::TransportStarted { id, at: at(2) }
            }
            _ => {
                start(&mut work, id, 1);
                Observation::TerminalBeforeEngine {
                    id,
                    at: at(2),
                    outcome: ClientOutcome::Canceled,
                }
            }
        };
        assert!(
            work.step(StepInput {
                now: at(2),
                observations: &[bad],
                halt: None
            })
            .is_err(),
            "invalid case {case}"
        );
        assert!(!work.is_finished());
        assert!(
            work.step(StepInput {
                now: at(2),
                observations: &[],
                halt: None
            })
            .is_err(),
            "poison retained for case {case}"
        );
    }
}

#[test]
fn pending_client_request_holds_source_concurrency_until_real_settlement() {
    let (_root, mut work, request) = fixture(None, 2);
    let output = step(&mut work, 9, &[]);
    assert!(
        output.submits.is_empty(),
        "the pending client path occupies concurrency=1"
    );
    start(&mut work, request.id, 10);
    assert!(sent(&mut work, request.id, 12).submits.is_empty());
    arrive(&mut work, request.id, 12);
    let output = step(
        &mut work,
        20,
        &[
            Observation::Token {
                id: request.id,
                at: at(20),
                token_id: 7,
            },
            terminal(&request, 12, 20, TerminalStatus::Completed),
        ],
    );
    assert_eq!(output.submits.len(), 1);
    assert_eq!(output.submits[0].ready_at, at(20));
    // Explicitly settle the new pending request rather than leaving orphan work.
    let second = output.submits[0].id;
    assert_eq!(halt(&mut work, 20).cancels, [second]);
    step(
        &mut work,
        20,
        &[Observation::WithdrawnBeforeDispatch {
            id: second,
            at: at(20),
        }],
    );
    let report = finish(work, &[(request.id, TerminalStatus::Completed, 20, 1)]);
    assert_eq!(report.to_json()["ledger"]["withdrawn"], 1);
}

#[test]
fn actual_engine_arrival_echo_is_checked_not_transport_start() {
    let (_root, mut work, request) = fixture(None, 1);
    start(&mut work, request.id, 2);
    sent(&mut work, request.id, 5);
    arrive(&mut work, request.id, 9);
    assert!(
        work.step(StepInput {
            now: at(10),
            observations: &[terminal(&request, 2, 10, TerminalStatus::Failed)],
            halt: None
        })
        .is_err()
    );
}

#[test]
fn failed_lifecycle_publication_retains_assumptions_without_benchmark_rows() {
    let (root, mut work, request) = fixture(None, 1);
    assert!(
        work.step(StepInput {
            now: at(2),
            observations: &[Observation::EngineArrived {
                id: request.id,
                at: at(2)
            }],
            halt: None,
        })
        .is_err()
    );
    let failed = work
        .finish(
            LedgerDigestBuilder::new().finish(),
            EngineEvidence {
                format: "opaque-host-evidence".into(),
                body: json!({"not_a_benchmark": true}),
            },
        )
        .err()
        .expect("a poisoned lifecycle cannot publish success");
    let dir = root.path().join("failed");
    failed.report.write_artifacts(&dir).unwrap();
    let raw: Value =
        serde_json::from_slice(&std::fs::read(dir.join("failed-report.json")).unwrap()).unwrap();
    let text = std::fs::read_to_string(dir.join("failed-report.txt")).unwrap();
    assert_eq!(raw["verdict"], "failed");
    assert!(raw["records"].is_null());
    assert!(
        raw["host"]["facts"]["client_path_model"]
            .as_str()
            .unwrap()
            .contains("not calibrated")
    );
    assert!(text.contains("No valid benchmark result"));
    assert!(!dir.join("report.json").exists());
}

#[test]
fn future_or_retrospective_timer_arming_facts_are_refused() {
    for (step_ms, event_ms) in [(2, 3), (3, 2)] {
        let (_root, mut work, request) = fixture(None, 1);
        assert!(
            work.step(StepInput {
                now: at(step_ms),
                observations: &[Observation::TransportStarted {
                    id: request.id,
                    at: at(event_ms)
                }],
                halt: None
            })
            .is_err()
        );
    }
}
