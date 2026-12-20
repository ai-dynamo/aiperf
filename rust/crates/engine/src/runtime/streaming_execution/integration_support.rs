// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual shadow-replay operation and native issuer owners for integration proofs.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use aiperf_workloads::streaming::progress::StreamRunIdentity;
use aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot;
use aiperf_workloads::timing::StopConfig;
use anyhow::Result;

use crate::capture::execute::live_publisher::LivePublisherInputs;
use crate::request::native_transport::NativeTransportExecution;
use crate::runtime::extensions::AIPerfRegistry;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_workloads::input::execution_input::DatasetStreamsSpecV2;

use {
    crate::runtime::streaming_execution::ShadowReplayPreparedOperation,
    crate::runtime::streaming_execution::SynthesisAuthority,
};

/// Supplied owners and authored configuration of the actual prepared operation.
pub struct ShadowReplayPreparedOperationParts {
    /// Effective run seed for native graph-window request identity. `0` when the
    /// run authored none, matching the production constructor's
    /// `run.random_seed.unwrap_or(0)`.
    pub run_seed: u64,
    /// Original logical stream-run identity.
    pub run_identity: StreamRunIdentity,
    /// Original benchmark identity.
    pub benchmark_id: String,
    /// Authored artifact root.
    pub artifact_dir: PathBuf,
    /// Optional live publication owner.
    pub live_publisher: Option<LivePublisherInputs>,
    /// Original content synthesis authority.
    pub synthesis_authority: SynthesisAuthority,
    /// Optional authored action bound.
    pub max_actions: Option<u64>,
    /// Original phase stop conditions.
    pub stop: StopConfig,
    /// Complete authored stream configuration.
    pub streams: DatasetStreamsSpecV2,
    /// Actual native transport factory.
    pub binding: Arc<dyn NativeTransportExecution>,
    /// Original product registry owner.
    pub product_registry: Arc<AIPerfRegistry>,
    /// Authored transport identity.
    pub transport_id: String,
    /// Actual endpoint registry owner.
    pub endpoint_registry: EndpointRegistry,
    /// Complete validated endpoint profiles.
    pub endpoint_profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
    /// Original endpoint origins.
    pub endpoint_urls: Vec<String>,
    /// The exact prepared profile consumed by issuer construction.
    pub default_profile: ValidatedEndpointProfileV2,
    /// Authored model identity.
    pub model: String,
    /// Original run metadata.
    pub run_metadata: BTreeMap<String, String>,
    /// Optional original restored snapshot owner.
    pub restored: Option<Arc<PreparedStreamingSnapshot>>,
}

/// Retains the actual prepared operation without replacing its issuer constructor.
pub struct ShadowReplayPreparedOperationProbe(ShadowReplayPreparedOperation);

impl ShadowReplayPreparedOperationProbe {
    /// Installs every supplied field on the actual prepared operation.
    pub fn new(parts: ShadowReplayPreparedOperationParts) -> Self {
        Self(ShadowReplayPreparedOperation {
            run_seed: parts.run_seed,
            run_identity: parts.run_identity,
            benchmark_id: parts.benchmark_id,
            artifact_dir: parts.artifact_dir,
            live_publisher: parts.live_publisher,
            synthesis_authority: parts.synthesis_authority,
            max_actions: parts.max_actions,
            stop: parts.stop,
            streams: parts.streams,
            binding: parts.binding,
            product_registry: parts.product_registry,
            transport_id: parts.transport_id,
            endpoint_registry: parts.endpoint_registry,
            endpoint_profiles: parts.endpoint_profiles,
            endpoint_urls: parts.endpoint_urls,
            default_profile: parts.default_profile,
            model: parts.model,
            run_metadata: parts.run_metadata,
            restored: parts.restored,
        })
    }

    /// Builds the actual native issuer, executor and report pump.
    pub fn build_issuer(
        &self,
        clock: Rc<dyn Clock>,
        start_ns: i64,
        stop: StopConfig,
    ) -> Result<StreamingIssuerProbe> {
        self.0
            .build_issuer(clock, start_ns, stop)
            .map(|(issuer, executor, reports)| {
                (issuer.runtime, executor, StreamingReportPumpProbe(reports))
            })
    }
}

/// The original issuer tuple with its private report owner retained opaquely.
pub type StreamingIssuerProbe = (
    Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    Rc<dyn RequestExecutor>,
    StreamingReportPumpProbe,
);

/// Retains the actual report pump independently of executor record extraction.
pub struct StreamingReportPumpProbe(
    Rc<crate::capture::execute::capture_service::reports::CaptureReportPump>,
);

impl StreamingReportPumpProbe {
    /// Awaits the original report seal without draining or replacing executor records.
    pub async fn seal_reports(&self) -> Result<()> {
        self.0.seal_reports().await
    }
}
