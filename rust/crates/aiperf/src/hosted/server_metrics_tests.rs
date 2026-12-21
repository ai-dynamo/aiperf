// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted scrape conversion and phase windows over the live accumulator.

use crate::hosted::*;
use aiperf_core::model::metrics::ServerMetricsRecord;
use aiperf_workloads::hosted::server_metrics::{HostedServerMetrics, MetricsPhaseSidecar};
use std::collections::BTreeMap;

/// Server metrics over the explicitly composed live results accumulator.
fn hosted_metrics() -> HostedServerMetrics {
    HostedServerMetrics::new(
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory().create(),
    )
}

/// The accumulated records in the core-owned live model.
fn records(metrics: &HostedServerMetrics) -> Vec<ServerMetricsRecord> {
    metrics.accumulator.records().unwrap()
}

fn converted(
    at: SimInstant,
    families: &[MetricFamilyValue],
) -> Result<ServerMetricsRecord, EmbedError> {
    let mut metrics = hosted_metrics();
    metrics.observe(at, families)?;
    Ok(records(&metrics).into_iter().next().unwrap())
}

#[test]
fn text_report_renders_string_values_without_json_quotes_or_escapes() {
    let text = aiperf_workloads::hosted::server_metrics::render_text(&serde_json::json!({
        "records": [],
        "phases": [{"name":"profile", "start_ns":1, "end_ns":2,
            "limitations":["no \"counter\" mapping"]}],
        "limitations":["client counts remain ledger-derived"]
    }));
    assert!(text.contains("Phase profile: 1..2 ns\n"), "{text}");
    assert!(
        text.contains("  Limitation: no \"counter\" mapping\n"),
        "{text}"
    );
    assert!(
        text.contains("Limitation: client counts remain ledger-derived\n"),
        "{text}"
    );
    assert!(!text.contains("\\\"counter"), "{text}");
}

#[test]
fn unquoted_metrics_text_keeps_control_characters_escaped() {
    let text = aiperf_workloads::hosted::server_metrics::render_text(&serde_json::json!({
        "phases": [{"name":"profile\nforged", "start_ns":1, "end_ns":2,
            "limitations":["first\rsecond"]}],
        "limitations":["tab\tvalue"]
    }));
    assert!(text.contains("Phase profile\\nforged: 1..2 ns"), "{text}");
    assert!(text.contains("Limitation: first\\rsecond"), "{text}");
    assert!(text.contains("Limitation: tab\\tvalue"), "{text}");
    assert!(!text.contains("\nforged"), "{text}");
    assert!(!text.contains('\r'), "{text}");
}

fn families() -> Vec<MetricFamilyValue> {
    let labels = BTreeMap::from([
        ("worker".into(), "worker-2".into()),
        ("dp_rank".into(), "1".into()),
    ]);
    vec![
        MetricFamilyValue {
            name: "vllm:request_success_total".into(),
            kind: MetricKindValue::Counter,
            samples: vec![MetricSampleValue {
                labels: labels.clone(),
                value: MetricValue::Scalar(17.0),
            }],
        },
        MetricFamilyValue {
            name: "vllm:num_requests_running".into(),
            kind: MetricKindValue::Gauge,
            samples: vec![MetricSampleValue {
                labels: labels.clone(),
                value: MetricValue::Scalar(2.0),
            }],
        },
        MetricFamilyValue {
            name: "vllm:request_latency_seconds".into(),
            kind: MetricKindValue::Histogram,
            samples: vec![MetricSampleValue {
                labels,
                value: MetricValue::Histogram {
                    buckets: vec![(0.125, 2), (0.75, 5), (f64::INFINITY, 7)],
                    sum: 3.5,
                    count: 7,
                },
            }],
        },
    ]
}

#[test]
fn engine_metrics_scrape_preserves_families_labels_and_cumulative_buckets() {
    let now = SimInstant::from_nanos(11);
    let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new_at(0));
    let executor = crate::hosted::executor::EmbedExecutor::new(
        clock,
        0,
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    );
    let observation = Observation::EngineMetrics {
        at: now,
        families: families(),
    };
    executor
        .observe(&observation, now, &tokio::task::LocalSet::new())
        .unwrap();
    let metrics = executor.server_metrics.borrow();
    let records = records(&metrics);
    let record = &records[0];
    assert_eq!(record.timestamp_ns, 11);
    assert_eq!(record.endpoint_url, "simulated://engine/metrics");
    assert_eq!(record.metrics.len(), 3);
    assert_eq!(record.endpoint_latency_ns, None);
    for family in families() {
        use aiperf_core::model::metrics::{MetricSample, PrometheusMetricType};
        let name = if family.kind == MetricKindValue::Counter {
            family.name.strip_suffix("_total").unwrap_or(&family.name)
        } else {
            &family.name
        };
        let converted = &record.metrics[name];
        assert_eq!(
            converted.metric_type,
            match family.kind {
                MetricKindValue::Counter => PrometheusMetricType::Counter,
                MetricKindValue::Gauge => PrometheusMetricType::Gauge,
                MetricKindValue::Histogram => PrometheusMetricType::Histogram,
            }
        );
        assert_eq!(converted.samples.len(), family.samples.len());
        for (actual, expected) in converted.samples.iter().zip(family.samples) {
            assert_eq!(actual.labels(), &expected.labels);
            match (actual, expected.value) {
                (MetricSample::Scalar { value: actual, .. }, MetricValue::Scalar(expected)) => {
                    assert_eq!(*actual, expected)
                }
                (
                    MetricSample::Histogram { value: actual, .. },
                    MetricValue::Histogram {
                        buckets,
                        sum,
                        count,
                    },
                ) => {
                    assert_eq!(actual.sum, Some(sum));
                    assert_eq!(actual.count, Some(count as f64));
                    assert_eq!(actual.buckets.len(), buckets.len());
                    for (bound, count) in buckets {
                        let key = if bound == f64::INFINITY {
                            "+Inf".into()
                        } else {
                            bound.to_string()
                        };
                        assert_eq!(actual.buckets[&key], count as f64);
                        if bound.is_finite() {
                            assert_eq!(key.parse::<f64>().unwrap().to_bits(), bound.to_bits());
                        }
                    }
                }
                _ => panic!("conversion changed sample shape"),
            }
        }
    }
}

#[test]
fn live_counter_naming_keeps_atlas_metrics() {
    use aiperf_core::model::metrics::Phase;
    use aiperf_results::server_metrics::{
        MetricsTextParser, PrometheusTextParser, ServerMetricsAccumulator,
        ServerMetricsPhaseBoundary,
    };
    use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
    use std::{cell::RefCell, rc::Rc};
    let metrics = Rc::new(RefCell::new(hosted_metrics()));
    let sidecar = MetricsPhaseSidecar::new(
        metrics.clone(),
        Rc::new(RefCell::new(crate::hosted::executor::State::default())),
        0,
        "profile".into(),
        Phase::Profiling,
        Some(0),
    );
    sidecar.on_phase_start(0);
    let names = [
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:num_preemptions_total",
    ];
    let snapshot = |values: [f64; 3]| {
        names
            .into_iter()
            .zip(values)
            .map(|(name, value)| MetricFamilyValue {
                name: name.into(),
                kind: MetricKindValue::Counter,
                samples: vec![MetricSampleValue {
                    labels: BTreeMap::new(),
                    value: MetricValue::Scalar(value),
                }],
            })
            .collect::<Vec<_>>()
    };
    metrics
        .borrow_mut()
        .observe(SimInstant::from_nanos(0), &snapshot([50.0, 100.0, 1.0]))
        .unwrap();
    metrics
        .borrow_mut()
        .observe(SimInstant::from_nanos(10), &snapshot([70.0, 140.0, 4.0]))
        .unwrap();
    sidecar.on_phase_end(10);

    // The oracle side uses the actual live exposition parser, never the
    // hosted converter: a shared naming defect must not pass this test.
    let parser = PrometheusTextParser::default();
    let mut before = converted(SimInstant::from_nanos(0), &[]).unwrap();
    before.metrics = parser.parse_classic("# TYPE vllm:prefix_cache_hits_total counter\nvllm:prefix_cache_hits_total 50\n# TYPE vllm:prefix_cache_queries_total counter\nvllm:prefix_cache_queries_total 100\n# TYPE vllm:num_preemptions_total counter\nvllm:num_preemptions_total 1\n").unwrap();
    let mut after = converted(SimInstant::from_nanos(10), &[]).unwrap();
    after.metrics = parser.parse_classic("# TYPE vllm:prefix_cache_hits_total counter\nvllm:prefix_cache_hits_total 70\n# TYPE vllm:prefix_cache_queries_total counter\nvllm:prefix_cache_queries_total 140\n# TYPE vllm:num_preemptions_total counter\nvllm:num_preemptions_total 4\n").unwrap();
    assert_eq!(records(&metrics.borrow())[0].metrics, before.metrics);
    assert_eq!(records(&metrics.borrow())[1].metrics, after.metrics);
    before.benchmark_phase = Some(Phase::Profiling);
    after.benchmark_phase = Some(Phase::Profiling);
    let mut live = ServerMetricsAccumulator::new();
    live.ingest_record(before.clone()).unwrap();
    live.ingest_record(after.clone()).unwrap();
    live.set_phase_boundary(ServerMetricsPhaseBoundary {
        phase: Phase::Profiling,
        start_ns: 0,
        end_ns: 10,
        start_records: BTreeMap::from([(before.endpoint_url.clone(), before)]),
        end_records: BTreeMap::from([(after.endpoint_url.clone(), after)]),
    })
    .unwrap();
    let expected = live.summarize_phase(Phase::Profiling, None);
    let expected = serde_json::to_value(expected.sidecar_metrics()).unwrap();
    assert_eq!(
        expected["prefix_cache_hit_rate"]["series"][0]["stats"]["Gauge"]["avg"],
        50.0
    );
    assert_eq!(
        expected["num_preemptions"]["series"][0]["stats"]["Gauge"]["avg"],
        3.0
    );
    let actual = &metrics.borrow().report()["phases"][0]["metrics"];
    assert_eq!(actual, &expected);
}

#[test]
fn counter_suffix_normalization_is_kind_specific_and_refuses_collisions() {
    let mut input = families();
    input[1].name = "load_total".into();
    input[2].name = "latency_total".into();
    let record = converted(SimInstant::from_nanos(0), &input).unwrap();
    assert!(record.metrics.contains_key("vllm:request_success"));
    assert!(!record.metrics.contains_key("vllm:request_success_total"));
    assert!(record.metrics.contains_key("load_total"));
    assert!(record.metrics.contains_key("latency_total"));
    let mut alias = input[0].clone();
    alias.name = "vllm:request_success".into();
    input.push(alias);
    assert!(converted(SimInstant::from_nanos(0), &input).is_err());
}

#[test]
fn out_of_run_engine_metrics_are_rejected_without_retaining_a_scrape() {
    let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new_at(19));
    let executor = crate::hosted::executor::EmbedExecutor::new(
        clock,
        19,
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    );
    let local = tokio::task::LocalSet::new();
    for invalid_ns in [18, 21] {
        let observation = Observation::EngineMetrics {
            at: SimInstant::from_nanos(invalid_ns),
            families: families(),
        };
        assert!(
            matches!(executor.observe(&observation, SimInstant::from_nanos(20), &local), Err(EmbedError::Contract(ContractViolation::MetricsTimestampOutsideRun { at, origin, now })) if at.as_nanos() == invalid_ns && origin.as_nanos() == 19 && now.as_nanos() == 20)
        );
        assert!(records(&executor.server_metrics.borrow()).is_empty());
    }
    let at_origin = Observation::EngineMetrics {
        at: SimInstant::from_nanos(19),
        families: families(),
    };
    executor
        .observe(&at_origin, SimInstant::from_nanos(20), &local)
        .unwrap();
    assert_eq!(records(&executor.server_metrics.borrow()).len(), 1);
}

#[test]
fn unavailable_report_does_not_claim_zero_scrapes() {
    let text = aiperf_workloads::hosted::server_metrics::render_text(
        &serde_json::json!({"simulated": true, "error": "accumulation failed"}),
    );
    assert!(text.contains("accumulation failed"), "{text}");
    assert!(!text.contains("0 engine-reported scrapes"), "{text}");
}

#[test]
fn conversion_refuses_loss_instead_of_rounding_or_overwriting() {
    let at = SimInstant::from_nanos(0);
    let mut input = families();
    if let MetricValue::Histogram { buckets, .. } = &mut input[2].samples[0].value {
        buckets[0].1 = (1_u64 << 53) + 1;
    }
    assert!(converted(at, &input).is_err());
    if let MetricValue::Histogram { buckets, .. } = &mut input[2].samples[0].value {
        buckets[0].1 = u64::MAX;
    }
    assert!(converted(at, &input).is_err());
    let mut input = families();
    input.push(input[0].clone());
    assert!(converted(at, &input).is_err());
    let mut input = families();
    input[0].kind = MetricKindValue::Histogram;
    let mut metrics = hosted_metrics();
    assert!(metrics.observe(at, &input).is_err());
    assert!(records(&metrics).is_empty());
}

#[test]
fn phase_slicing_uses_the_live_accumulator_and_never_invents_boundaries() {
    use aiperf_core::model::metrics::Phase;
    use aiperf_results::server_metrics::{ServerMetricsAccumulator, ServerMetricsPhaseBoundary};
    use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
    use std::{cell::RefCell, rc::Rc};
    let metrics = Rc::new(RefCell::new(hosted_metrics()));
    let state = Rc::new(RefCell::new(crate::hosted::executor::State::default()));
    let sidecar = MetricsPhaseSidecar::new(
        metrics.clone(),
        state.clone(),
        0,
        "profile".into(),
        Phase::Profiling,
        Some(0),
    );
    sidecar.on_phase_start(0);
    let start = families();
    let mut end = families();
    end[0].samples[0].value = MetricValue::Scalar(22.0);
    if let MetricValue::Histogram {
        buckets,
        sum,
        count,
    } = &mut end[2].samples[0].value
    {
        *buckets = vec![(0.125, 3), (0.75, 7), (f64::INFINITY, 10)];
        *sum = 4.5;
        *count = 10;
    }
    metrics
        .borrow_mut()
        .observe(SimInstant::from_nanos(0), &start)
        .unwrap();
    metrics
        .borrow_mut()
        .observe(SimInstant::from_nanos(10), &end)
        .unwrap();
    sidecar.on_phase_end(10);
    assert!(state.borrow().scrape);
    let mut live = ServerMetricsAccumulator::new();
    let mut before = converted(SimInstant::from_nanos(0), &start).unwrap();
    let mut after = converted(SimInstant::from_nanos(10), &end).unwrap();
    before.benchmark_phase = Some(Phase::Profiling);
    after.benchmark_phase = Some(Phase::Profiling);
    live.ingest_record(before.clone()).unwrap();
    live.ingest_record(after.clone()).unwrap();
    live.set_phase_boundary(ServerMetricsPhaseBoundary {
        phase: Phase::Profiling,
        start_ns: 0,
        end_ns: 10,
        start_records: BTreeMap::from([(before.endpoint_url.clone(), before)]),
        end_records: BTreeMap::from([(after.endpoint_url.clone(), after)]),
    })
    .unwrap();
    let expected = live.summarize_phase(Phase::Profiling, None);
    assert!(!expected.sidecar_metrics().is_empty());
    assert_eq!(
        metrics.borrow().report()["phases"][0]["metrics"],
        serde_json::to_value(expected.sidecar_metrics()).unwrap()
    );
    let empty = MetricsPhaseSidecar::new(
        metrics.clone(),
        state,
        1,
        "empty".into(),
        Phase::Profiling,
        Some(1),
    );
    empty.on_phase_start(11);
    empty.on_phase_end(12);
    let report = metrics.borrow().report();
    assert_eq!(
        report["phases"][1]["limitations"].as_array().unwrap().len(),
        2
    );
    assert_eq!(report["phases"][1]["metrics"], serde_json::json!({}));
}

#[test]
fn native_empty_phase_keeps_real_boundaries_without_waiting_for_scrape() {
    let mut work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::new(|clock, executor| {
            Box::pin(async move {
                let sidecars: Vec<
                    std::rc::Rc<
                        dyn aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar,
                    >,
                > = vec![std::rc::Rc::new(MetricsPhaseSidecar::new(
                    executor.server_metrics.clone(),
                    executor.state.clone(),
                    0,
                    "empty".into(),
                    aiperf_core::model::metrics::Phase::Profiling,
                    Some(0),
                ))];
                // These are the same native lifecycle helpers used by the
                // scheduled phase runtime. No request is needed to date a phase.
                aiperf_workloads::scheduled_phase::runtime::start_phase_sidecars(
                    &sidecars,
                    clock.as_ref(),
                    "scheduled",
                )
                .await
                .map_err(|error| EmbedError::Lowering(Box::new(error)))?;
                aiperf_workloads::scheduled_phase::runtime::finish_phase_sidecars(
                    &sidecars,
                    clock.as_ref(),
                    "scheduled",
                    true,
                )
                .await
                .map_err(|error| EmbedError::Lowering(Box::new(error)))?;
                Ok(())
            })
        }),
        HostDisclosure {
            label: "empty engine".into(),
            facts: BTreeMap::new(),
        },
    );
    let now = SimInstant::from_nanos(19);
    assert!(
        work.start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap()
        .scrape
    );
    assert!(work.is_finished());
    let report = match work.finish(
        LedgerDigestBuilder::new().finish(),
        EngineEvidence {
            format: "test".into(),
            body: serde_json::Value::Null,
        },
    ) {
        Ok(report) => report,
        Err(failed) => panic!("unexpected failure: {:?}", failed.cause),
    };
    let phase = &report.to_json()["server_metrics"]["phases"][0];
    assert_eq!(phase["name"], "empty");
    assert_eq!(phase["start_ns"], 19);
    assert_eq!(phase["end_ns"], 19);
    assert_eq!(phase["limitations"].as_array().unwrap().len(), 2);
    let text = report.render_text();
    assert!(text.contains("Phase empty: 19..19 ns\n"), "{text}");
    assert!(!text.contains("Phase \"empty\""), "{text}");
}

#[test]
fn engine_metrics_report_section_is_simulated_and_separate_from_client_counts() {
    let mut work = HostedWorkload::scripted(
        crate::hosted::reactor::BodyFactory::new(|_, _| Box::pin(async { Ok(()) })),
        HostDisclosure {
            label: "AISim-shaped test".into(),
            facts: BTreeMap::new(),
        },
    );
    let now = SimInstant::from_nanos(0);
    work.start(
        now,
        aiperf_results::metrics::native_report_observer_factory(),
        aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
    )
    .unwrap();
    work.step(StepInput {
        now,
        observations: &[Observation::EngineMetrics {
            at: now,
            families: families(),
        }],
        halt: None,
    })
    .unwrap();
    let report = match work.finish(
        LedgerDigestBuilder::new().finish(),
        EngineEvidence {
            format: "test".into(),
            body: serde_json::Value::Null,
        },
    ) {
        Ok(report) => report,
        Err(failed) => panic!("unexpected failure: {:?}", failed.cause),
    };
    let json = report.to_json();
    assert_eq!(json["server_metrics"]["simulated"], true);
    assert_eq!(
        json["server_metrics"]["records"][0]["metrics"]["vllm:request_success"]["samples"][0]["Scalar"]
            ["value"],
        17.0
    );
    assert_eq!(json["ledger"]["by_status"], serde_json::json!([0, 0, 0, 0]));
    assert!(report.render_text().contains("Server metrics (SIMULATED)"));
}
