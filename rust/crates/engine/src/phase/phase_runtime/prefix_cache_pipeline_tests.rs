// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache totals through the real prepared source, scheduler, executor and capture service.
//! Physical worker-thread and full shard-composition proofs remain separate tests.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::model::distributed::issuance::DirectIssuanceAuthority;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_workloads::timing::NoopPhaseObserver;
use serde_json::json;
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::MetricsConfig,
    aiperf_core::model::metrics::Phase,
};

use crate::capture::execute::prefix_cache::PrefixCacheLookup;
use aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier;
use aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases;
use aiperf_workloads::scheduling::agentic_tree::build_tree_specs;
use {
    crate::capture::execute::capture_service::CaptureService,
    crate::capture::execute::capture_service::CaptureServiceRequest,
    crate::capture::execute::capture_service::RunCapturePolicy,
};
use {
    crate::phase::phase_runtime::agentic_idle_activity_tests::conversations,
    crate::phase::phase_runtime::agentic_idle_activity_tests::phase_plan,
};
use {
    crate::request::transport::dry_run::DryRunTransportConfigV2,
    crate::request::transport::dry_run::FakeRequestExecutorFactory,
};
use {
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::RequestExecutorFactory,
};

pub(super) fn assert_ratio(summary: &AccumulatorSummary, hits: u64, total: u64) {
    let result = summary
        .result(MetricTagId::TheoreticalPrefixCacheHit)
        .unwrap();
    let aiperf_core::model::metrics::MetricResultData::Ratio(stats) = &result.data else {
        panic!("expected block ratio, got {result:?}");
    };
    assert_eq!(result.unit, "%");
    assert_eq!(stats.sum, hits);
    assert_eq!(stats.count, total);
    assert_eq!(stats.avg.as_f64(), Some(100.0 * hits as f64 / total as f64));
}

fn run_cache_pipeline(folded: bool, credit_dispatch: bool) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let mut rows = conversations();
        // Warmup executes original 0,1,2 (primer0 + pressure1,2), profiling3..6.
        // Source outer indices are90..96, deliberately unrelated to these keys.
        for (turn, (hit, total)) in rows[0].turns.iter_mut().zip([
            (5, 10),
            (2, 4),
            (7, 14),
            (1, 2),
            (90, 100),
            (-8, 3),
            (77, 0),
        ]) {
            turn.theoretical_prefix_cache_hit_blocks = hit;
            turn.theoretical_prefix_cache_total_blocks = total;
        }
        let source = Arc::new(build_tree_specs(&rows).unwrap());
        let lookup = PrefixCacheLookup::from_trees(source).unwrap().unwrap();
        let config = MetricsConfig::default();
        let params: DryRunTransportConfigV2 = serde_json::from_value(json!({
            "ttft_ms": 1.0, "itl_ms": 0.0,
            "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0, "clock": "sim"
        }))
        .unwrap();
        let backend = FakeRequestExecutorFactory::new(params.params())
            .build(ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: runtime_clock.clone(),
                real_clock_anchor: RealClockAnchor::now(),
                base_urls: vec!["http://dry-run.invalid".into()],
                model: "test-model".into(),
                transport: Default::default(),
                prepared_endpoints: None,
                credit_materializer: None,
                virtual_worker_width: None,
                worker_labels: None,
                token_accounting: None,
                content_server_base: None,
            })
            .unwrap();
        backend.set_run_origin(0).unwrap();
        let prepared = CaptureService::build(CaptureServiceRequest {
            request_checkpoint: None,
            output_worker: None,
            selected_outputs: None,
            profile_contract:
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
            clock: runtime_clock.clone(),
            origin_ns: 0,
            metrics_config: config,
            policy: RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: folded,
                drops_agentic_overflow_records: true,
            },
            issuance: Rc::new(DirectIssuanceAuthority::new()),
            phase_ordinal_bases: HashMap::from([
                ("warmup".to_owned(), 0),
                ("profiling".to_owned(), 3),
            ]),
            lane_paths: crate::kernel::output_worker::RecordLanePaths::default(),
            execution_backend: backend.clone(),
            model: "test-model".into(),
            worker_label: None,
            prefix_cache_lookup: Some(lookup),
        })
        .unwrap();
        let capture = prepared.capture;
        let handoff = new_warmup_handoff_carrier();
        let phased = run_scheduled_phases(
            vec![
                phase_plan(
                    &rows,
                    handoff.clone(),
                    capture.clone(),
                    true,
                    credit_dispatch,
                ),
                phase_plan(&rows, handoff, capture.clone(), false, credit_dispatch),
            ],
            runtime_clock.clone(),
            prepared.dispatcher,
            Rc::new(NoopPhaseObserver),
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
        let issued = phased
            .reports
            .iter()
            .flat_map(|phase| &phase.report.turns)
            .map(|turn| (turn.uuid, turn.issued_offset_ns))
            .collect::<HashMap<_, _>>();
        prepared.reports.seal_reports().await.unwrap();
        let drained = if folded {
            Vec::new()
        } else {
            backend.drain_records(runtime_clock.now_ns()).unwrap()
        };
        backend.shutdown().await.unwrap();
        let retained = if folded {
            Vec::new()
        } else {
            capture.finish(&issued, drained).unwrap()
        };
        if !folded {
            assert_eq!(retained.len(), 7);
            assert_eq!(
                retained
                    .iter()
                    .map(|r| r.ingest.turn_index)
                    .collect::<Vec<_>>(),
                (0..7).collect::<Vec<_>>()
            );
        }
        for _ in 0..2 {
            let totals = capture.prefix_cache_totals(&retained).unwrap();
            let mut warmup = AccumulatorSummary::default();
            totals.inject_summary(Phase::Warmup, &mut warmup);
            assert_ratio(&warmup, 14, 28);
            let mut profiling = AccumulatorSummary::default();
            totals.inject_summary(Phase::Profiling, &mut profiling);
            assert_ratio(&profiling, 91, 105);
            let mut authored = AccumulatorSummary::default();
            totals.inject_authored(0, Phase::Profiling, &mut authored);
            assert_ratio(&authored, 91, 105);
            let mut synthetic = AccumulatorSummary::default();
            totals.inject_authored(0, Phase::Warmup, &mut synthetic);
            assert!(
                synthetic
                    .result(MetricTagId::TheoreticalPrefixCacheHit)
                    .is_none()
            );
        }
    });
    assert!(!outcome.deadlocked, "native cache pipeline must settle");
}

#[test]
fn prefix_cache_real_pipeline_retained_and_folded_awaited() {
    for folded in [false, true] {
        run_cache_pipeline(folded, false);
    }
}

#[test]
fn prefix_cache_real_pipeline_retained_and_folded_credit_returns() {
    for folded in [false, true] {
        run_cache_pipeline(folded, true);
    }
}
