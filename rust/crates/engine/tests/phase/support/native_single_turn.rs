// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original native scheduled capture and report reconciliation fixture.

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_engine::transports::http::sink::TransportSink;
use aiperf_workloads::multiturn::ConversationSource;
use aiperf_workloads::scheduling::{
    ancillary::parse_base_urls,
    scheduled::{ScheduledAncillaryPolicies, ScheduledRunReport, Workload},
};
use aiperf_workloads::timing::StopConfig;
use std::rc::Rc;

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_single_turn_dataset_online(
    base_url: String,
    model: String,
    conversations: Box<dyn ConversationSource>,
    concurrency: usize,
    http2: bool,
    record_processors: Vec<Rc<dyn TurnRecordProcessor>>,
    prepared_endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
) -> anyhow::Result<ScheduledRunReport> {
    use aiperf_engine::kernel::{output_worker::RecordLanePaths, shutdown::finish_with_shutdown};
    use aiperf_engine::phase::phase_runtime::run_scheduled_workload_with_processors;
    use aiperf_workloads::scheduling::scheduled::SingleTurnDatasetWorkload;
    use {
        aiperf_engine::capture::execute::capture::CapturePhaseProcessor,
        aiperf_engine::capture::execute::capture_service::CaptureService,
        aiperf_engine::capture::execute::capture_service::CaptureServiceRequest,
        aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
    };

    let workload: Rc<dyn Workload> =
        Rc::new(SingleTurnDatasetWorkload::new(conversations, concurrency)?);
    let base_urls = parse_base_urls(&base_url)?;
    let clock: Rc<dyn Clock> = RealClock::new();
    let start_ns = clock.now_ns();
    let sink = TransportSink::new_multi(clock.clone(), start_ns, &base_urls, model.clone(), http2)?
        .with_prepared_endpoints(prepared_endpoints);
    let backend = aiperf_engine::request::turn_execution::build_colocated_for_probe(
        sink,
        None,
        clock.clone(),
    );
    let service = CaptureService::build(CaptureServiceRequest {
        request_checkpoint: None,
        clock: clock.clone(),
        origin_ns: start_ns,
        metrics_config: MetricsConfig::default(),
        policy: RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: false,
            drops_agentic_overflow_records: false,
        },
        issuance: Rc::new(aiperf_core::model::distributed::DirectIssuanceAuthority::new()),
        phase_ordinal_bases: Default::default(),
        lane_paths: RecordLanePaths::default(),
        output_worker: None,
        selected_outputs: None,
        profile_contract:
            aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        execution_backend: backend.clone(),
        model,
        worker_label: None,
        prefix_cache_lookup: None,
    })?
    .into_probe_parts();
    let mut record_processors = record_processors;
    record_processors.insert(
        0,
        Rc::new(CapturePhaseProcessor {
            capture: service.capture,
            phase: aiperf_core::model::metrics::Phase::Profiling,
            identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                phase_index: 0,
                authored_phase_index: None,
                phase_name: "profiling".into(),
                phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                profiling_index: Some(0),
            },
            has_credit_timestamp: false,
            fanout: None,
        }),
    );
    let report = run_scheduled_workload_with_processors(
        workload,
        clock.clone(),
        start_ns,
        service.dispatcher,
        StopConfig::default(),
        false,
        ScheduledAncillaryPolicies::default(),
        record_processors,
    )
    .await;
    let sealed = service.reports.seal_reports().await;
    let mut native = aiperf_results::metrics::MetricsAccumulator::new();
    let mut successful_records = 0_usize;
    let mut error_records = 0_usize;
    let drained = if sealed.is_ok() {
        backend.drain_records(clock.now_ns()).map(|records| {
            for (_, record) in records {
                if aiperf_core::model::metrics::outcome::Outcome::of_record(&record)
                    .is_unsuccessful()
                {
                    error_records += 1;
                } else {
                    successful_records += 1;
                }
                native.process_record(&record);
            }
        })
    } else {
        Ok(())
    };
    let cleanup = finish_with_shutdown(sealed, drained, "single-turn dataset records");
    let cleanup = finish_with_shutdown(
        cleanup,
        backend.shutdown().await,
        "single-turn dataset execution",
    );
    let mut report = finish_with_shutdown(report, cleanup, "single-turn dataset reports")?;
    report.native_metrics = native.summarize();
    assert_eq!(
        report
            .native_metrics
            .finite_value(aiperf_core::model::report::metric_tag::MetricTagId::RequestCount)
            .unwrap_or(0.0),
        successful_records as f64,
    );
    assert_eq!(
        report
            .native_metrics
            .finite_value(aiperf_core::model::report::metric_tag::MetricTagId::ErrorRequestCount)
            .unwrap_or(0.0),
        error_records as f64,
    );
    Ok(report)
}
