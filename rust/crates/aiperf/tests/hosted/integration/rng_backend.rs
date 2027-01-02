// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-environment differential through public preparation and published reports.

use super::zero_delay_host;
use aiperf_test_support::isolation::ran_in_child;
use aiperf_workloads::hosted::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

#[test]
fn hosted_poisson_ignores_ambient_rng_backend() {
    assert_backend_invariant("poisson");
}

#[test]
fn hosted_gamma_ignores_ambient_rng_backend() {
    assert_backend_invariant("gamma");
}

fn has_interarrival_variation(arrivals: &[i64]) -> bool {
    let mut chronological = arrivals.to_vec();
    chronological.sort_unstable();
    let gaps: Vec<_> = chronological
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    gaps.windows(2).any(|pair| pair[0] != pair[1])
}

#[test]
fn jitter_guard_rejects_constant_rate_and_simultaneous_arrivals() {
    // Report rows are ordered by request id, not arrival time.
    assert!(!has_interarrival_variation(&[30, 10, 0, 20]));
    assert!(!has_interarrival_variation(&[10, 10, 10, 10]));
    assert!(has_interarrival_variation(&[60, 10, 0, 30]));
}

fn assert_backend_invariant(pattern: &str) {
    let root = tempfile::tempdir().unwrap();
    let mut reports = Vec::new();
    let mut native = Vec::new();
    for (index, backend) in [
        Some("python"),
        Some("python"),
        Some("rust"),
        Some("rust"),
        None,
        None,
    ]
    .into_iter()
    .enumerate()
    {
        let path = root.path().join(index.to_string());
        assert!(ran_in_child(
            concat!(module_path!(), "::backend_child"),
            &[
                ("AIPERF_RNG_BACKEND", backend),
                ("AIPERF_TEST_RNG_PATTERN", Some(pattern)),
                (
                    "AIPERF_TEST_RNG_PRIME_CACHE",
                    Some(if index % 2 == 0 { "no" } else { "yes" })
                ),
                ("AIPERF_TEST_RNG_REPORT_DIR", Some(path.to_str().unwrap()))
            ],
        ));
        let bytes = std::fs::read(path.join("report.json")).unwrap();
        let report: Value = serde_json::from_slice(&bytes).unwrap();
        let arrivals: Vec<_> = report["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["simulation_timing"]["ready_at_ns"].as_i64().unwrap())
            .collect();
        assert_eq!(arrivals.len(), 8, "{report}");
        assert!(
            has_interarrival_variation(&arrivals),
            "must exercise distributed inter-arrival draws, not a constant rate"
        );
        let draws: Value =
            serde_json::from_slice(&std::fs::read(path.join("native.json")).unwrap()).unwrap();
        println!(
            "pattern={pattern} backend={backend:?} arrivals_ns={arrivals:?} native={draws} stamp={}",
            report["stamp"]
        );
        native.push(draws);
        reports.push((
            bytes,
            std::fs::read(path.join("report.txt")).unwrap(),
            arrivals,
            std::fs::read(path.join("submissions.json")).unwrap(),
        ));
    }
    assert_eq!(
        reports[0], reports[1],
        "same Python environment must repeat"
    );
    assert_eq!(reports[2], reports[3], "same Rust environment must repeat");
    assert_eq!(reports[4], reports[5], "unset environment must repeat");
    assert_eq!(
        reports[0], reports[4],
        "unset backend uses hosted Python policy"
    );
    assert_eq!(native[0], native[1]);
    assert_eq!(native[2], native[3]);
    assert_eq!(native[0], native[4]);
    assert_ne!(
        native[0], native[2],
        "native RNG must still honor the environment"
    );
    assert_eq!(
        reports[0].2, reports[2].2,
        "identical authored seed must not silently change arrival draws with ambient RNG backend"
    );
    assert_eq!(
        reports[0].0, reports[2].0,
        "published JSON must be byte-identical"
    );
    assert_eq!(
        reports[0].1, reports[2].1,
        "published text must be byte-identical"
    );
    assert_eq!(
        reports[0].3, reports[2].3,
        "submitted token payloads and independent digest must be identical"
    );
}

#[test]
#[ignore = "subprocess helper; requires AIPERF_TEST_RNG_REPORT_DIR"]
fn backend_child() {
    let destination =
        std::path::PathBuf::from(std::env::var_os("AIPERF_TEST_RNG_REPORT_DIR").unwrap());
    let pattern = std::env::var("AIPERF_TEST_RNG_PATTERN").unwrap_or_else(|_| "poisson".into());
    let mut phase = json!({"name": "measure", "kind": "profiling", "type": pattern, "rate": 10.0, "requests": 8});
    if pattern == "gamma" {
        phase["smoothness"] = json!(2.0);
    }
    // Half the child runs prime the process cache before hosted preparation;
    // the others prove a hosted pin cannot initialize that cache to Python.
    let primed =
        (std::env::var("AIPERF_TEST_RNG_PRIME_CACHE").as_deref() == Ok("yes")).then(native_draws);
    let document = json!({
        "schemaVersion": "2.0", "randomSeed": 7,
        "benchmark": {
            "model": "mock-model",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
            "tokenizer": {"name": "builtin"},
            "dataset": {"type": "synthetic", "entries": 4, "prompts": {"isl": 4, "osl": 2}},
            "phases": [phase],
            "server_metrics": {"enabled": false}
        }
    })
    .to_string();
    // PreparedWorkload is Send: its policy must survive a thread handoff.
    let prepared = std::thread::spawn(move || {
        let prepared = prepare(
            AuthoredRun {
                config: ConfigSource::Text(&document),
                overrides: RunOverrides::default(),
            },
            &HostEnvironment::default(),
        )
        .unwrap_or_else(|e| panic!("prepare: {e:?}"));
        native_draws(); // the preparation scope has restored native selection
        prepared
    })
    .join()
    .unwrap();
    let native = native_draws();
    if let Some(primed) = primed {
        assert_eq!(native, primed);
    }
    let mut work = prepared
        .participant(HostDisclosure {
            label: "fixed-latency RNG differential engine".into(),
            facts: BTreeMap::new(),
        })
        .unwrap();
    let mut now = 1_000;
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
    let mut submissions = Vec::new();
    for turn in 0..1_000 {
        assert_eq!(
            native_draws(),
            native,
            "hosted start/step leaked its RNG policy"
        );
        assert!(output.cancels.is_empty());
        assert!(!output.scrape);
        for request in output.submits {
            submissions.push(json!({"at_ns": now, "id": request.id.as_uuid_bytes(), "tokens": request.prompt.ids.as_ref(), "output_tokens": request.max_output_tokens}));
            pending.entry(now).or_default().push(Observation::Admitted {
                id: request.id,
                at: instant(now),
                reused_tokens: 0,
            });
            let end = now + 100;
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
        assert!(turn < 999, "host drive did not quiesce");
        let next = [
            pending.first_key_value().map(|(&at, _)| instant(at)),
            output.next_wakeup,
        ]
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
    let digest = ledger.finish();
    let host = json!({"submissions": submissions, "digest": digest.per_request_hash});
    let report = work
        .finish(
            digest,
            EngineEvidence {
                format: "rng-test".into(),
                body: json!({"latency_ns": 100}),
            },
        )
        .unwrap_or_else(|failed| panic!("finish: {:?}", failed.cause));
    report.write_artifacts(&destination).unwrap();
    std::fs::write(
        destination.join("submissions.json"),
        serde_json::to_vec(&host).unwrap(),
    )
    .unwrap();
    std::fs::write(
        destination.join("native.json"),
        serde_json::to_vec(&native).unwrap(),
    )
    .unwrap();
    assert_eq!(native_draws(), native);
}

fn native_draws() -> Value {
    use aiperf_core::rng::{
        ConfiguredRandomGenerator, PythonRandomGenerator, RandomGenerator, RngRoot,
        RuntimeRngBackend, RustRandomGenerator,
    };
    let expected = if std::env::var("AIPERF_RNG_BACKEND").as_deref() == Ok("rust") {
        RuntimeRngBackend::Rust
    } else {
        RuntimeRngBackend::Python
    };
    assert_eq!(aiperf_core::rng::configured_runtime_rng_backend(), expected);
    let mut seeded = ConfiguredRandomGenerator::from_seed_or_entropy(Some(7));
    let mut derived = RngRoot::new(Some(7))
        .derive_generator::<ConfiguredRandomGenerator>("hosted-rng-native-probe");
    let actual = [seeded.random(), derived.random()];
    let reference = match expected {
        RuntimeRngBackend::Python => [
            PythonRandomGenerator::from_seed_or_entropy(Some(7)).random(),
            RngRoot::new(Some(7))
                .derive_generator::<PythonRandomGenerator>("hosted-rng-native-probe")
                .random(),
        ],
        RuntimeRngBackend::Rust => [
            RustRandomGenerator::from_seed(Some(7)).random(),
            RngRoot::new(Some(7))
                .derive_generator::<RustRandomGenerator>("hosted-rng-native-probe")
                .random(),
        ],
    };
    assert_eq!(
        actual, reference,
        "native constructors must honor environment outside hosted scope"
    );
    json!(actual)
}
