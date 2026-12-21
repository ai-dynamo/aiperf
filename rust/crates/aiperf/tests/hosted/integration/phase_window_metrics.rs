// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Published phase windows from public preparation and a host-driven follower clock.

use super::zero_delay_host;
use aiperf_workloads::hosted::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const ORIGIN: i64 = 1_000;
const LATENCY: i64 = 100;

fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

fn metrics(at: i64) -> Observation {
    Observation::EngineMetrics {
        at: instant(at),
        families: vec![MetricFamilyValue {
            name: "vllm:request_success_total".into(),
            kind: MetricKindValue::Counter,
            samples: vec![MetricSampleValue {
                labels: BTreeMap::new(),
                // Deliberately unlike the independent client's two completions.
                value: MetricValue::Scalar(17.0 + (at - ORIGIN) as f64 / LATENCY as f64),
            }],
        }],
    }
}

fn run_and_publish(answer_scrapes: bool) -> (Value, String, Vec<i64>) {
    let root = tempfile::tempdir().unwrap();
    let document = json!({
        "schemaVersion": "2.0", "randomSeed": 17,
        "benchmark": {
            "model": "mock-model",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
            "tokenizer": {"name": "builtin"},
            "dataset": {"type": "synthetic", "entries": 1, "prompts": {"isl": 4, "osl": 2}},
            "phases": [
                {"name": "warm", "kind": "warmup", "type": "concurrency", "concurrency": 1,
                 "requests": 1, "exclude_from_results": true, "seamless": false},
                {"name": "measure", "kind": "profiling", "type": "concurrency", "concurrency": 1,
                 "requests": 1, "exclude_from_results": false, "seamless": false}
            ],
            "server_metrics": {"enabled": true},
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
    .unwrap_or_else(|error| panic!("prepare: {error:?}"))
    .participant(HostDisclosure {
        label: "phase-window fixed-latency engine".into(),
        facts: BTreeMap::new(),
    })
    .unwrap_or_else(|error| panic!("participant: {error:?}"));
    let mut now = ORIGIN;
    let output = work
        .start(
            instant(now),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let mut output = zero_delay_host(output, &mut work);
    let mut pending: BTreeMap<i64, Vec<Observation>> = BTreeMap::new();
    let mut ledger = LedgerDigestBuilder::new();
    let mut scrape_requests = Vec::new();
    let mut submissions = Vec::new();
    for turn in 0..100 {
        assert!(output.cancels.is_empty(), "fixture has no cancellation");
        if output.scrape {
            scrape_requests.push(now);
            if answer_scrapes {
                // The next delta step delivers the snapshot at the requested instant,
                // even when that step also retires the final phase.
                pending.entry(now).or_default().push(metrics(now));
            }
        }
        for request in output.submits {
            submissions.push(now);
            pending.entry(now).or_default().push(Observation::Admitted {
                id: request.id,
                at: instant(now),
                reused_tokens: 0,
            });
            let end = now + LATENCY;
            for token_id in 0..request.max_output_tokens {
                pending.entry(end).or_default().push(Observation::Token {
                    id: request.id,
                    at: instant(end),
                    token_id,
                });
            }
            pending.entry(end).or_default().push(Observation::Terminal {
                id: request.id,
                at: instant(end),
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival: instant(now),
                    input_tokens: request.prompt.ids.len() as u32,
                },
                usage: Usage::default(),
                cause: None,
            });
            // Independent host records, not participant report data.
            ledger
                .record(
                    request.id,
                    TerminalStatus::Completed,
                    instant(end),
                    request.max_output_tokens,
                )
                .unwrap();
        }
        if work.is_finished() && pending.is_empty() {
            break;
        }
        assert!(turn < 99, "host drive did not quiesce");
        let next_fact = pending.first_key_value().map(|(&at, _)| instant(at));
        let next = [next_fact, output.next_wakeup]
            .into_iter()
            .flatten()
            .min()
            .expect("parked with an obligation");
        assert!(next >= instant(now));
        now = next.as_nanos();
        let observations = pending.remove(&now).unwrap_or_default();
        output = work
            .step(StepInput {
                now: next,
                observations: &observations,
                halt: None,
            })
            .unwrap();
        output = zero_delay_host(output, &mut work);
    }
    assert!(work.is_finished());
    assert_eq!(submissions, [ORIGIN, ORIGIN + LATENCY]);
    let report = work
        .finish(
            ledger.finish(),
            EngineEvidence {
                format: "phase-window-test".into(),
                body: json!({"latency_ns": LATENCY}),
            },
        )
        .unwrap_or_else(|failed| panic!("finish: {:?}", failed.cause));
    let destination = root.path().join("published");
    let publication = report.write_artifacts(&destination).unwrap();
    assert!(publication.paths.contains(&destination.join("report.json")));
    assert!(publication.paths.contains(&destination.join("report.txt")));
    #[cfg(unix)]
    assert_eq!(publication.cleanup_deferred.len(), 1);
    assert!(
        publication
            .cleanup_deferred
            .iter()
            .all(|path| !publication.paths.contains(path))
    );
    // Assertions below consume only the published bytes, never report.to_json().
    let json =
        serde_json::from_slice(&std::fs::read(destination.join("report.json")).unwrap()).unwrap();
    let text = std::fs::read_to_string(destination.join("report.txt")).unwrap();
    (json, text, scrape_requests)
}

fn assert_windows(report: &Value, text: &str) {
    let phases = report["server_metrics"]["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2);
    for (index, (name, kind, start, end, profiling_index)) in [
        ("warm", "warmup", ORIGIN, ORIGIN + LATENCY, Value::Null),
        (
            "measure",
            "profiling",
            ORIGIN + LATENCY,
            ORIGIN + 2 * LATENCY,
            json!(0),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let phase = &phases[index];
        assert_eq!(phase["phase_index"], index);
        assert_eq!(phase["name"], name);
        assert_eq!(phase["kind"], kind);
        assert_eq!(phase["profiling_index"], profiling_index);
        assert_eq!(phase["start_ns"], start);
        assert_eq!(phase["end_ns"], end);
        assert!(
            text.contains(&format!("Phase {name}: {start}..{end} ns")),
            "{text}"
        );
    }
    assert_eq!(report["ledger"]["submitted"], 2);
    assert_eq!(report["ledger"]["by_status"], json!([2, 0, 0, 0]));
    assert_eq!(report["server_metrics"]["simulated"], true);
    assert_eq!(
        report["server_metrics"]["comparison"]["status"],
        "unavailable"
    );
    assert!(text.contains("Server metrics (SIMULATED)"), "{text}");
    assert!(
        text.contains("client request counts remain ledger-derived"),
        "{text}"
    );
    assert!(
        text.contains("Server-versus-client comparison unavailable"),
        "{text}"
    );
}

#[test]
fn scheduled_phase_windows_reach_published_reports() {
    let (report, text, requests) = run_and_publish(true);
    assert_windows(&report, &text);
    assert_eq!(requests, [ORIGIN, ORIGIN + LATENCY, ORIGIN + 2 * LATENCY]);
    let metrics = &report["server_metrics"];
    let records = metrics["records"].as_array().unwrap();
    assert_eq!(records.len(), 3, "{metrics}");
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["timestamp_ns"], ORIGIN + index as i64 * LATENCY);
        assert_eq!(
            record["metrics"]["vllm:request_success"]["samples"][0]["Scalar"]["value"],
            17.0 + index as f64
        );
    }
    for phase in metrics["phases"].as_array().unwrap() {
        assert_eq!(phase["limitations"], json!([]), "{phase}");
        assert_eq!(
            phase["metrics"]["vllm:request_success"]["series"][0]["stats"]["Counter"]["total"], 1.0,
            "{phase}"
        );
    }
    assert!(text.contains("3 engine-reported scrapes"), "{text}");
    assert!(!text.contains("no exact-timestamp"), "{text}");
}

#[test]
fn scheduled_phase_without_scrapes_publishes_no_invented_measurements() {
    let (report, text, requests) = run_and_publish(false);
    assert_windows(&report, &text);
    assert_eq!(requests, [ORIGIN, ORIGIN + LATENCY, ORIGIN + 2 * LATENCY]);
    assert_eq!(report["server_metrics"]["records"], json!([]));
    for phase in report["server_metrics"]["phases"].as_array().unwrap() {
        // Lifecycle times are real; engine boundary snapshots/measurements are absent.
        assert_eq!(phase["metrics"], json!({}), "{phase}");
        assert_eq!(phase["metadata"]["endpoints_successful"], json!([]));
        assert_eq!(phase["metadata"]["endpoint_info"], json!({}));
        assert_eq!(
            phase["limitations"],
            json!([
                "no exact-timestamp start scrape; no substitute baseline was invented",
                "no exact-timestamp end scrape; no substitute final snapshot was invented"
            ])
        );
    }
    assert!(
        text.contains("no substitute baseline was invented"),
        "{text}"
    );
    assert!(
        text.contains("no substitute final snapshot was invented"),
        "{text}"
    );
}
