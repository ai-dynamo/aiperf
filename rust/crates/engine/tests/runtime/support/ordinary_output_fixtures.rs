// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original ordinary-output paths and capture-construction fixtures.

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_core::request_execution::dispatch::{
    MeasuredContext, MeasuredOutcome, PreparedTurn, RequestExecutor, RequestReportDelivery,
};
use aiperf_engine::kernel::output_worker::OutputWorkerHandle;
use aiperf_engine::kernel::output_worker::RecordLanePaths;
use aiperf_results::records::{OutputsArtifact, OutputsWallClock, RecordArtifact};
use anyhow::{Result, bail};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use {
    aiperf_engine::capture::execute::capture_service::CaptureServiceRequest,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};

fn paths(root: &Path) -> RecordLanePaths {
    RecordLanePaths {
        records: Some(RecordArtifact {
            path: root.join("records.jsonl"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        raw: Some(RecordArtifact {
            path: root.join("raw.jsonl"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        records_csv: Some(root.join("records.csv")),
        outputs: Some(OutputsArtifact {
            path: root.join("outputs.json"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        ..Default::default()
    }
}

pub(super) fn request(root: &Path, output: Option<OutputWorkerHandle>) -> CaptureServiceRequest {
    CaptureServiceRequest {
        request_checkpoint: None,
        clock: Rc::new(SimClock::new()),
        origin_ns: 0,
        metrics_config: MetricsConfig::default(),
        policy: RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: true,
            drops_agentic_overflow_records: false,
        },
        issuance: Rc::new(aiperf_core::model::distributed::DirectIssuanceAuthority::new()),
        phase_ordinal_bases: HashMap::new(),
        lane_paths: paths(root),
        output_worker: output,
        selected_outputs: None,
        profile_contract: ProfileArtifactContract::Native,
        execution_backend: Rc::new(InertExecutor),
        model: "test-model".into(),
        worker_label: None,
        prefix_cache_lookup: None,
    }
}

struct InertExecutor;

#[async_trait(?Send)]
impl RequestExecutor for InertExecutor {
    fn set_run_origin(&self, _: i64) -> Result<()> {
        Ok(())
    }
    fn is_response_settled(&self, _: uuid::Uuid) -> bool {
        false
    }
    fn inference_dimensions(&self, _: &TurnToSend) -> aiperf_core::model::metrics::ModelEndpoint {
        Default::default()
    }
    fn configure_measurement(
        &self,
        _: aiperf_core::model::metrics::MetricsConfig,
        _: i64,
        _: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        Ok(())
    }
    async fn execute_turn_measured_cancellable(
        &self,
        _: TurnToSend,
        _: &str,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        bail!("capture fixture accepts no operations")
    }
    async fn execute_measured_cancellable(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        bail!("capture fixture accepts no operations")
    }
    async fn execute_measured_streaming_cancellable(
        &self,
        _: PreparedTurn,
        _: MeasuredContext,
        _: &dyn Fn(i64),
        _: &dyn aiperf_core::model::exchange::measure::TurnResponseObserver,
        _: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        bail!("capture fixture accepts no operations")
    }
    // Both barriers are genuinely empty: every execution method refuses before acceptance.
    async fn finish_reports(&self) -> Result<()> {
        Ok(())
    }
    async fn seal_reports(&self) -> Result<()> {
        Ok(())
    }
}
